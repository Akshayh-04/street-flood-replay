"""Six hours ahead: which storms will flood streets, and which corners?

Every input was public at least 6 hours before the first rain: two forecast runs, the state of the air,
official flood watches, predicted tides, and each corner's own flood record.
Each test period is predicted using only earlier storms.
"""
import glob
import sys
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pyproj import Transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer
from contest import CALLS, CLUES, HISTORY, all_models
from experiments import caught_in_top
from get_early import AIR, HALF, HOURS, storm_runs
from radar_test import PLACE

warnings.filterwarnings("ignore")
NYC_ZONES = {"NYZ072", "NYZ073", "NYZ074", "NYZ075", "NYZ176", "NYZ178"}
PERIODS = ["2024-01-01", "2025-01-01", "2025-07-01", "2026-01-01", "2026-07-01", "2027-01-01"]
RAIN = ["rain_total", "rain_peak", "rain_peak_near", "older_total", "older_peak_near", "both_peak_near", "both_total"]
RAIN = ["six_" + name for name in RAIN]


def load(part):
    names, values = [], []
    for path in sorted(glob.glob(f"data/raw/early/{part}_*.npz")):
        file = np.load(path)
        names.append(file["names"])
        values.append(file["values"])
    names, values = np.concatenate(names), np.concatenate(values)
    print(part, values.shape, "missing", round(float(np.isnan(values[:, :, 0, 0]).mean()), 4))
    return names, values


def cells(table):
    grid = Transformer.from_crs(4326, "+proj=lcc +lat_0=38.5 +lon_0=-97.5 +lat_1=38.5 +lat_2=38.5 +R=6371229", always_xy=True)
    x0, y0 = grid.transform(-73.97, 40.70)
    x, y = grid.transform(table["longitude"].values, table["latitude"].values)
    return (HALF - np.round((y - y0) / 3000)).astype(int), (HALF + np.round((x - x0) / 3000)).astype(int)


def watches():
    parts = [pd.read_csv(path) for path in glob.glob("data/raw/early/watch_*.csv")]
    alerts = pd.concat(parts)
    alerts = alerts[alerts["ugc"].isin(NYC_ZONES)]
    for name in ("utc_prodissue", "utc_issue", "utc_expire"):
        alerts[name] = pd.to_datetime(alerts[name])
    return alerts


def build():
    table = pd.read_pickle("data/clean/table_all.pkl")
    row, col = cells(table)
    series = np.zeros((len(table), 24, 4), dtype="float32")
    where = {storm: np.flatnonzero(table["storm"].values == storm) for storm in table["storm"].unique()}
    for channel, part in enumerate(("newer", "older")):
        names, values = load(part)
        values = np.nan_to_num(values[:, 0]).reshape(-1, HOURS, 2 * HALF, 2 * HALF)
        for block, storm in zip(values, names[::HOURS, 0]):
            for number in where.get(storm, []):
                r, c = row[number], col[number]
                series[number, :HOURS, channel * 2] = block[:, r, c]
                series[number, :HOURS, channel * 2 + 1] = block[:, r - 4:r + 5, c - 4:c + 5].max(axis=(1, 2))
    table["six_rain_total"], table["six_rain_peak"] = series[:, :, 0].sum(1), series[:, :, 0].max(1)
    table["six_rain_peak_near"], table["six_older_total"] = series[:, :, 1].max(1), series[:, :, 2].sum(1)
    table["six_older_peak_near"] = series[:, :, 3].max(1)
    table["six_both_peak_near"] = (table["six_rain_peak_near"] + table["six_older_peak_near"]) / 2
    table["six_both_total"] = (table["six_rain_total"] + table["six_older_total"]) / 2

    names, values = load("air")
    city = values[:, :, HALF - 6:HALF + 7, HALF - 6:HALF + 7]
    mean = pd.DataFrame(np.nanmean(city, axis=(2, 3)), columns=list(AIR))
    mean["cape_max"] = np.nanmax(city[:, list(AIR).index("cape")], axis=(1, 2))
    mean["steer_speed"] = np.hypot(mean["steer_east"], mean["steer_north"])
    mean["storm"], mean["moment"] = names[:, 0], np.tile(["now", "start", "later"], len(names) // 3)
    air = mean.pivot(index="storm", columns="moment").dropna(axis=1, how="all")
    air.columns = [f"air_{name}_{moment}" for name, moment in air.columns]
    storm = air.copy()
    alerts = watches()
    tide = pd.concat(pd.read_csv(path) for path in sorted(glob.glob("data/raw/early/tide_plan_*.csv")))
    tide.columns = ["time", "level"]
    tide = tide.assign(time=pd.to_datetime(tide["time"])).drop_duplicates("time").set_index("time")["level"].astype(float).sort_index()
    starts = table.groupby("storm")["start"].first()
    for number, run, wait in storm_runs():
        begin = run + pd.Timedelta(hours=wait)
        known = alerts[(alerts["utc_prodissue"] <= begin - pd.Timedelta("6h")) & (alerts["utc_issue"] <= begin + pd.Timedelta("18h"))
                       & (alerts["utc_expire"] >= begin)]
        storm.loc[number, "watch"] = float(len(known) > 0)
        if number in starts.index:
            storm.loc[number, "tide_plan"] = tide[starts[number]:starts[number] + pd.Timedelta("18h")].max()
    table = table.merge(storm, left_on="storm", right_index=True, how="left")
    return table, series, [name for name in storm.columns]


def folds(table):
    for first, last in zip(PERIODS[:-1], PERIODS[1:]):
        yield (table["start"] < first).values, ((table["start"] >= first) & (table["start"] < last)).values


def storm_question(table, weather):
    """One row per storm. Will at least 3 corners flood?"""
    rain = ["six_both_peak_near", "six_both_total", "six_rain_peak_near", "six_older_peak_near"]
    storm = table.groupby("storm").agg({**{name: "max" for name in rain}, **{name: "first" for name in weather + ["rain_before_72h", "season_sin", "season_cos", "start", "fc_peak_nearby"]}, "flood": "sum", "sensor_id": "size"})
    storm["bad"] = (storm["flood"] >= 3).astype(int)
    sets = {"6h rain forecast": rain, "6h rain + air + watch + tide": rain + weather + ["rain_before_72h", "season_sin", "season_cos"],
            "6h rain + moisture + slow storms": rain + [name for name in weather if any(key in name for key in ("water_in_air", "dew_point", "steer_speed", "cape_max"))]}
    guess = {name: np.full(len(storm), np.nan) for name in sets}
    for train, test in folds(storm):
        for name, columns in sets.items():
            middle = storm.loc[train, columns].median()
            x, x_new = storm.loc[train, columns].fillna(middle), storm.loc[test, columns].fillna(middle)
            y = storm.loc[train, "bad"]
            simple = make_pipeline(QuantileTransformer(n_quantiles=50, output_distribution="normal"), LogisticRegression(C=0.03, max_iter=2000)).fit(x, y)
            forest = RandomForestClassifier(500, min_samples_leaf=5, max_features=0.3, random_state=1, n_jobs=-1).fit(x, y)
            guess[name][test] = (simple.predict_proba(x_new)[:, 1] + forest.predict_proba(x_new)[:, 1]) / 2
    tested = ~np.isnan(guess["6h rain forecast"])
    part = storm[tested]
    guess = {name: value[tested] for name, value in guess.items()}
    guess["RULE biggest 6h rain forecast"], guess["RULE official flood watch"] = part["six_both_peak_near"].values, part["watch"].values
    guess["RULE older run only (12h)"] = part["six_older_peak_near"].values  # surely published 6 hours ahead
    print(f"\n1. WHICH STORMS? {len(part)} storms since 2024, {part['bad'].sum()} flooded 3+ corners, holding {part.loc[part.bad == 1, 'flood'].sum()} of {part['flood'].sum()} floods")
    random = np.random.default_rng(1)
    base = guess["RULE biggest 6h rain forecast"]
    picks = [pick for pick in random.integers(0, len(part), (2000, len(part))) if part["bad"].values[pick].sum() > 1]
    for name, value in guess.items():
        gaps = [roc_auc_score(part["bad"].values[p], value[p]) - roc_auc_score(part["bad"].values[p], base[p]) for p in picks]
        top = value >= np.sort(value)[::-1][max(1, len(value) // 5) - 1]
        if name == "RULE official flood watch":
            top = value > 0  # a watch is simply on or off
        print(f"   {name:34} AUC {roc_auc_score(part['bad'], value):.2f}  precision {average_precision_score(part['bad'], value):.2f}  "
              f"alert on {top.mean():.0%} of storms: catches {part['bad'][top].sum()}/{part['bad'].sum()} bad storms, {part['flood'][top].sum() / part['flood'].sum():.0%} of floods"
              f"  | AUC gap to rule {np.percentile(gaps, 2.5):+.2f} to {np.percentile(gaps, 97.5):+.2f}")
    storm.loc[storm.index[tested], "danger"] = guess["6h rain + air + watch + tide"]
    part.assign(**{"guess " + name: value for name, value in guess.items()}).to_pickle("data/clean/early_storms.pkl")
    print("   watches: on for", int(part["watch"].sum()), "storms,", int(part.loc[part.watch == 1, "bad"].sum()), "of them bad")
    return storm["danger"]


def corner_split(table, series, columns, train, test):
    middle = table.loc[train, columns].median()
    scale = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=0)
    x = np.clip(scale.fit_transform(table.loc[train, columns].fillna(middle)), -3, 3).astype("float32")
    x_new = np.clip(scale.transform(table.loc[test, columns].fillna(middle)), -3, 3).astype("float32")
    return all_models(x, series[train], table["flood"].values[train], x_new, series[test])


def corner_question(table, series, weather):
    place = PLACE + CLUES + CALLS + HISTORY + ["rain_before_72h", "season_sin", "season_cos"]
    sets = {"no weather": place, "6h rain": place + RAIN, "6h everything": place + RAIN + weather}
    blank = np.zeros_like(series)
    series = np.sqrt(np.clip(series, 0, None)) * 2
    jobs = [(name, train, test) for name in sets for train, test in folds(table)]
    found = Parallel(n_jobs=8)(delayed(corner_split)(table, blank if name == "no weather" else series, sets[name], train, test) for name, train, test in jobs)
    scores = {}
    for (name, train, test), result in zip(jobs, found):
        for model, guess in result.items():
            scores.setdefault((name, model), np.full(len(table), np.nan))[test] = guess
    tested = (table["start"] >= PERIODS[0]).values
    part = table[tested].reset_index(drop=True)
    scores = {f"{name} / {model}": value[tested] for (name, model), value in scores.items()}
    scores["LIST past floods"] = part["past_rate"].values
    scores["LIST x 6h rain forecast"] = (part["past_rate"] * part["six_both_peak_near"]).values
    scores["LIST x older run only (12h)"] = (part["past_rate"] * part["six_older_peak_near"]).values
    scores["LIST x storm danger"] = (part["past_rate"] * part["danger"]).values
    base = scores["LIST past floods"]
    pd.to_pickle({"part": part[["storm", "start", "sensor_id", "flood"]], "scores": scores}, "data/clean/early_corners.pkl")
    storms = part["storm"].unique()
    groups = {storm: np.flatnonzero(part["storm"].values == storm) for storm in storms}
    flood = part["flood"].values

    def top_share(value, rows):
        return flood[rows][value[rows] >= np.quantile(value[rows], 0.95)].sum() / max(flood[rows].sum(), 1)

    random = np.random.default_rng(1)
    picks = [np.concatenate([groups[storm] for storm in random.choice(storms, len(storms))]) for _ in range(300)]
    print(f"\n2. WHICH CORNERS? {len(part)} corner-storms since 2024, {flood.sum()} floods in {part.loc[part.flood == 1, 'storm'].nunique()} storms")
    print("   in-storm = checking 20% of corners in each flooding storm. any-storm = the riskiest 5% of all corner-storms")
    rows = []
    for name, value in scores.items():
        caught = caught_in_top(part, value)
        rows.append((name, caught["caught"].sum() / caught["all"].sum(), top_share(value, np.arange(len(part))), roc_auc_score(flood, value), value))
    for name, inside, top, auc, value in sorted(rows, key=lambda item: -item[2]):
        gaps = [top_share(value, pick) - top_share(base, pick) for pick in picks]
        print(f"   {name:38} in-storm {inside:.0%}  any-storm {top:.0%}  AUC {auc:.2f}  | any-storm gap to list {np.percentile(gaps, 2.5):+.0%} to {np.percentile(gaps, 97.5):+.0%}")


if __name__ == "__main__":
    table, series, weather = build()
    print("6h forecast against radar: corner peak r", round(table["six_rain_peak"].corr(table["radar_peak_1h"]), 2), " two runs together, nearby peak r", round(table["six_both_peak_near"].corr(table["radar_peak_1h"]), 2))
    table["danger"] = table["storm"].map(storm_question(table, weather))
    if "quick" not in sys.argv:
        corner_question(table, series, weather)
