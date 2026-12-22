"""Replay past storms in 15-minute steps. Would a live map flag each flood before the water rises?

At each step the model sees only radar that already existed. It guesses whether a 4+ inch flood
will begin at that corner in the next 60 minutes. Corners and storms it is scored on are unseen.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from build_table import load_events
from get_radar import NORTH, SHAPE, WEST, storm_hours
from radar_test import PLACE

DELAY = 5  # minutes for NOAA to publish a radar picture
FEATURES = ["rain_15m", "rain_30m", "rain_60m", "rain_3h", "rain_storm", "nearby_15m"] + PLACE


def build():
    table = pd.read_csv("data/clean/table_radar.csv", parse_dates=["start"])
    radar = np.load("data/clean/radar.npz")
    hourly = np.nan_to_num(radar["hourly"])
    hours, ends = storm_hours()
    heavy = np.nanmax(hourly.reshape(len(hourly), -1), axis=1) >= 0.2
    files = [np.load(f"data/raw/radar_quarter/{first:06}.npy") for first in range(0, heavy.sum() * 4, 400)]
    fine = np.repeat(hourly / 4, 4, axis=0)  # light hours: assume steady rain
    fine[np.repeat(heavy, 4)] = np.nan_to_num(np.concatenate(files))
    local = ends.tz_localize("UTC").tz_convert("America/New_York").tz_localize(None)
    times = pd.DatetimeIndex(np.repeat(local.values, 4)) - pd.to_timedelta(np.tile([45, 30, 15, 0], len(local)), "min")

    events = load_events()
    events = events[events["max_depth_inches"] >= 4]
    by_sensor = {name: group.sort_values("flood_start_time") for name, group in events.groupby("sensor_id")}
    row = ((NORTH - table["latitude"]) / 0.01).astype(int).clip(1, SHAPE[0] - 2).values
    col = ((table["longitude"] - WEST) / 0.01).astype(int).clip(1, SHAPE[1] - 2).values
    first_hour = pd.Series(np.arange(len(hours)), index=hours)
    first_hour = first_hour[~first_hour.index.duplicated()]
    parts, floods = [], []
    for number, item in enumerate(table.itertuples()):
        begin = first_hour[item.start] * 4
        steps = slice(begin, begin + int(item.storm_hours) * 4)
        r, c = row[number], col[number]
        rain = fine[steps, r, c]
        near = fine[steps, r - 1:r + 2, c - 1:c + 2].max(axis=(1, 2))
        total = np.cumsum(rain)
        back = lambda n: total - np.concatenate([np.zeros(min(n, len(total))), total[:-n] if n < len(total) else []])
        when = times[steps]
        start = pd.NaT
        if item.flood == 1:
            mine = by_sensor[item.sensor_id]
            mine = mine[(mine.flood_start_time >= item.start - pd.Timedelta("1h")) & (mine.flood_start_time <= when[-1] + pd.Timedelta("6h"))]
            if len(mine):
                start = mine.flood_start_time.iloc[0]
                floods.append({"row": number, "start": start, "peak": start + pd.Timedelta(minutes=mine.onset_time_mins.iloc[0])})
        wait = (start - when).total_seconds() / 60 if start is not pd.NaT else np.full(len(when), np.nan)
        part = pd.DataFrame({"row": number, "time": when, "rain_15m": rain, "rain_30m": back(2), "rain_60m": back(4),
                             "rain_3h": back(12), "rain_storm": total, "nearby_15m": near, "wait": wait})
        parts.append(part[part["rain_60m"] >= 0.1])
    steps = pd.concat(parts, ignore_index=True)
    steps["soon"] = ((steps["wait"] > 0) & (steps["wait"] <= 60)).astype(int)
    for name in PLACE + ["sensor_id_fold", "storm_fold"]:
        steps[name] = table[name].values[steps["row"]]
    return table, steps, pd.DataFrame(floods)


def one_fold(steps, columns, a, b):
    test = ((steps["sensor_id_fold"] == a) & (steps["storm_fold"] == b)).values
    # Leave out steps while the street is already flooded: they are neither a warning nor a miss.
    train = ((steps["sensor_id_fold"] != a) & (steps["storm_fold"] != b) & ~(steps["wait"] <= 0)).values
    picked = np.flatnonzero(train)
    keep = (steps["soon"].values[picked] == 1) | (np.random.default_rng(1).random(len(picked)) < 0.15)
    picked = picked[keep]
    model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=12, min_samples_leaf=40,
                                           l2_regularization=5, random_state=1)
    model.fit(steps[columns].values[picked], steps["soon"].values[picked])
    return test, model.predict_proba(steps.loc[test, columns].values)[:, 1]


def score(steps, columns):
    result = np.zeros(len(steps))
    for test, guess in Parallel(n_jobs=5)(delayed(one_fold)(steps, columns, a, b) for a in range(5) for b in range(5)):
        result[test] = guess
    return result


def report(table, steps, floods, column):
    print(f"\n{column}: corners flagged per real flood -> floods flagged before water rises / before the peak, median warning")
    for false_per_true in (1, 3, 5, 10, 20):
        best = None
        for cut in np.quantile(steps[column], 1 - np.geomspace(0.0001, 0.3, 60)):
            flagged = steps[steps[column] >= cut].groupby("row")["time"].min()
            hits = np.isin(flagged.index, floods["row"]).sum()
            if hits and (len(flagged) - hits) / hits <= false_per_true:
                best = flagged
        if best is None:
            continue
        lead = (floods["start"].values - (floods["row"].map(best) + pd.Timedelta(minutes=DELAY)).values) / np.timedelta64(1, "m")
        to_peak = lead + ((floods["peak"] - floods["start"]).dt.total_seconds() / 60).values
        print(f"   {false_per_true:2} false per true: caught at all {np.isfinite(lead).mean():.0%} | before rising {(lead > 0).mean():.0%}"
              f" | 15+ min before rising {(lead >= 15).mean():.0%} | before peak {(to_peak > 0).mean():.0%}"
              f" | median warning {np.nanmedian(lead):.0f} min to rise, {np.nanmedian(to_peak):.0f} to peak")


if __name__ == "__main__":
    table, steps, floods = build()
    print(len(steps), "steps,", steps["soon"].sum(), "with a flood starting within an hour,", len(floods), "floods")
    burst = steps[steps["row"].isin(floods["row"])].sort_values("rain_15m").groupby("row").tail(1).set_index("row")["time"]
    gap = (floods.set_index("row")["start"] - burst).dt.total_seconds() / 60
    print("minutes from the heaviest burst to water rising (clock check):", gap.quantile([.1, .25, .5, .75, .9]).round().tolist())
    print("minutes from rising to peak:", ((floods.peak - floods.start).dt.total_seconds() / 60).quantile([.25, .5, .75]).round().tolist())
    steps["model"] = score(steps, FEATURES)
    steps["rain_only"] = score(steps, FEATURES[:6])
    report(table, steps, floods, "model")
    report(table, steps, floods, "rain_only")
    steps[["row", "time", "rain_15m", "rain_60m", "model"]].to_pickle("data/clean/replay.pkl")
    floods.to_csv("data/clean/replay_floods.csv", index=False)
