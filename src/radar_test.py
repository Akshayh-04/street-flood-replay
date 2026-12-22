"""Same rows, same tests, but with radar rain in place of four gauges.

Pass mark, set before seeing results: the radar model must beat 311 flood calls on
floods found in the top 20% of corners, with a 95% range that stays above zero.
"""
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, roc_auc_score
from build_table import find_storms, load_rain
from experiments import (CITY_MAP, LAND, RAIN, SEED, caught_in_top, load, make_model, predict_unseen)
from get_radar import NORTH, WEST

warnings.filterwarnings("ignore")
RADAR = ["radar_total", "radar_peak_1h", "radar_peak_3h", "radar_peak_15m", "storm_hours", "rain_before_72h"]
PLACE = LAND + CITY_MAP


def add_radar(table):
    saved = np.load("data/clean/radar.npz")
    hours = pd.DatetimeIndex(saved["hours"])
    hourly = np.nan_to_num(saved["hourly"])
    quarter = np.nan_to_num(saved["quarter_peak"])
    storms = find_storms(load_rain())
    rows = np.floor((NORTH - table["latitude"].values) / 0.01).astype(int)
    cols = np.floor((table["longitude"].values - WEST) / 0.01).astype(int)
    result = np.zeros((len(table), 4))
    for storm, index in table.groupby("storm").indices.items():
        start, end = storms[storm]
        first, last = hours.searchsorted(start), hours.searchsorted(end)
        rain = hourly[first:last + 1][:, rows[index], cols[index]]
        burst = quarter[first:last + 1][:, rows[index], cols[index]]
        three = pd.DataFrame(rain).rolling(3, min_periods=1).sum().max().values
        result[index] = np.column_stack([rain.sum(axis=0), rain.max(axis=0), three, burst.max(axis=0)])
    table[["radar_total", "radar_peak_1h", "radar_peak_3h", "radar_peak_15m"]] = result
    return table


def check_against_gauges():
    """Radar cells over the gauges should rise and fall with them, best at zero hours of shift."""
    saved = np.load("data/clean/radar.npz")
    gauges = load_rain().reindex(pd.DatetimeIndex(saved["hours"]))
    from build_table import STATIONS
    for name, (lat, lon) in STATIONS.items():
        cell = pd.Series(np.nan_to_num(saved["hourly"][:, int((NORTH - lat) / 0.01), int((lon - WEST) / 0.01)]))
        gauge = gauges[name].reset_index(drop=True)
        shifts = {s: round(float(cell.corr(gauge.shift(s))), 2) for s in (-1, 0, 1)}
        print(f"  {name}: match by hour shift {shifts}, radar total / gauge total {cell.sum() / gauge.sum():.2f}")


def rate(caught):
    return caught["caught"].sum() / caught["all"].sum()


def split_again(table, seed):
    random = np.random.default_rng(seed)
    copy = table.copy()
    for column in ("sensor_id", "storm"):
        names = copy[column].unique()
        copy[column + "_fold"] = copy[column].map(dict(zip(names, random.permutation(len(names)) % 5)))
    return copy


def average_score(table, columns, seeds, fake=False):
    """Average the unseen predictions over several random splits, so no single lucky split decides."""
    def one(seed):
        copy = split_again(table, seed)
        if fake:
            places = copy.groupby("sensor_id")[PLACE].first()
            mixed = places.sample(frac=1, random_state=seed)
            mixed.index = places.index
            copy = copy.drop(columns=PLACE).merge(mixed, left_on="sensor_id", right_index=True).loc[table.index]
        scores = predict_unseen(copy, columns, "trees")
        return scores, caught_in_top(copy, scores)
    return Parallel(n_jobs=4)(delayed(one)(seed) for seed in seeds)


def compare(ours, other):
    """Redraw whole storms. `ours` is a list of results, one per split."""
    random = np.random.default_rng(SEED)
    mine = sum(part["caught"] for part in ours) / len(ours)
    total = other["all"]
    gaps = []
    for _ in range(3000):
        pick = random.integers(0, len(total), len(total))
        gaps.append((mine.values[pick].sum() - other["caught"].values[pick].sum()) / total.values[pick].sum())
    low, high = np.percentile(gaps, [2.5, 97.5])
    return f"{np.mean([rate(p) for p in ours]) - rate(other):+.1%} ({low:+.1%} to {high:+.1%})"


def main():
    print("RADAR CHECK")
    check_against_gauges()
    table = add_radar(load())
    floods = table[table["flood"] == 1]
    print("\nHEAVIEST RAIN WHEN IT FLOODED (380 floods)")
    print(f"  under 0.5 in/hour: gauges {(floods.rain_peak_1h < 0.5).mean():.0%}, radar {(floods.radar_peak_1h < 0.5).mean():.0%}")
    print(f"  at or under 1.5 in/hour: gauges {(floods.rain_peak_1h <= 1.5).mean():.0%}, radar {(floods.radar_peak_1h <= 1.5).mean():.0%}")
    print(f"  15-minute burst faster than 1.75 in/hour: {(floods.radar_peak_15m * 4 > 1.75).mean():.0%} of floods, "
          f"{(table[table.flood == 0].radar_peak_15m * 4 > 1.75).mean():.1%} of non-floods")

    print("\nMODELS, average of 8 random splits, unseen corners and unseen storms")
    seeds = range(200, 208)
    sets = {"gauges only": RAIN, "radar only": RADAR, "gauges + place": RAIN + PLACE, "radar + place": RADAR + PLACE}
    results = {}
    for name, columns in sets.items():
        results[name] = average_score(table, columns, seeds)
        found = [rate(caught) for _, caught in results[name]]
        auc = np.mean([roc_auc_score(table.flood, scores) for scores, _ in results[name]])
        precision = np.mean([average_precision_score(table.flood, scores) for scores, _ in results[name]])
        print(f"  {name:16} AUC {auc:.3f}  precision score {precision:.3f}  "
              f"found in top 20%: {np.mean(found):.1%} (splits {min(found):.0%} to {max(found):.0%})")

    print("\nPASS MARK: radar + place against each alternative")
    ours = [caught for _, caught in results["radar + place"]]
    for column in ("flood_calls_year", "clog_calls_year", "map_moderate_share_100m"):
        other = caught_in_top(table, table[column].values)
        print(f"  vs {column} ({rate(other):.0%}): {compare(ours, other)}")
    before = [caught for _, caught in results["gauges + place"]]
    print("  vs gauges + place, floods found:",
          f"{np.mean([rate(p) for p in ours]) - np.mean([rate(p) for p in before]):+.1%}")

    print("\nTRY TO BREAK IT")
    fake = [rate(caught) for _, caught in average_score(table, RADAR + PLACE, seeds, fake=True)]
    print(f"  fake land facts: {np.mean(fake):.1%}")
    late = table["start"].dt.year == 2026
    future = np.zeros(len(table))
    for fold in range(5):
        train = ~late & (table["sensor_id_fold"] != fold)
        test = late & (table["sensor_id_fold"] == fold)
        model = make_model("trees").fit(table.loc[train, RADAR + PLACE], table.loc[train, "flood"])
        future[test] = model.predict_proba(table.loc[test, RADAR + PLACE])[:, 1]
    calls = caught_in_top(table[late], table.loc[late, "flood_calls_year"].values)
    print(f"  trained before 2026, tested on 2026: {rate(caught_in_top(table[late], future[late])):.0%}, "
          f"311 calls {rate(calls):.0%}")
    known = table.sort_values("start").groupby("sensor_id").flood.transform(lambda f: f.cumsum() - f)
    print(f"  past floods at that sensor: {rate(caught_in_top(table, known.reindex(table.index).values)):.0%}")
    table.to_csv("data/clean/table_radar.csv", index=False)


if __name__ == "__main__":
    main()
