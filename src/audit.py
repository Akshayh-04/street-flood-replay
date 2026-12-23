"""Recompute the paper's main numbers from the raw files with separate code. Only raw data is used until step 6.

If this file and build_table.py agree, a bug would have to be in both.
"""
import csv
import glob
import math
from collections import defaultdict
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

HOUR = timedelta(hours=1)
STATIONS = {"NYC": (40.779, -73.969), "JFK": (40.639, -73.762), "LGA": (40.779, -73.880), "EWR": (40.683, -74.169)}


def read(path):
    with open(path) as file:
        return list(csv.DictReader(file))


def distance(lat1, lon1, lat2, lon2):
    """Kilometers between two points on a sphere."""
    a, b = math.radians(lat1), math.radians(lat2)
    part = math.sin((b - a) / 2) ** 2 + math.cos(a) * math.cos(b) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 12742 * math.asin(math.sqrt(part))


def hourly_rain():
    rain = defaultdict(dict)
    for path in sorted(glob.glob("data/raw/rain_*.csv")):
        for row in read(path):
            if row["p01i"] in ("", "M"):
                continue
            time = datetime.strptime(row["valid"], "%Y-%m-%d %H:%M") + timedelta(minutes=8)
            hour = time.replace(minute=0)
            rain[hour][row["station"]] = max(float(row["p01i"]), rain[hour].get(row["station"], 0))
    return rain


def storms_from(rain):
    wet = sorted(hour for hour, found in rain.items() if max(found.values()) >= 0.01)
    storms, start, last = [], wet[0], wet[0]
    for hour in wet[1:]:
        if hour - last > 6 * HOUR:
            storms.append((start, last))
            start = hour
        last = hour
    return storms + [(start, last)]


def flood_times():
    events, latest = defaultdict(list), datetime(2000, 1, 1)
    for row in read("data/raw/flood_events.csv"):
        time = datetime.fromisoformat(row["flood_start_time"]).replace(tzinfo=ZoneInfo("UTC"))
        time = time.astimezone(ZoneInfo("America/New_York")).replace(tzinfo=None)
        latest = max(latest, time)
        events[row["sensor_id"]].append((time, float(row["max_depth_inches"] or 0)))
    return events, latest


def rebuild():
    rain = hourly_rain()
    events, latest = flood_times()
    corners = [row for row in read("data/raw/sensors.csv") if row["tidally_influenced"] == "No"]
    for corner in corners:
        near = {name: 1 / distance(float(corner["latitude"]), float(corner["longitude"]), *spot) ** 2 for name, spot in STATIONS.items()}
        corner["near"] = {name: value / sum(near.values()) for name, value in near.items()}
        corner["on"] = datetime.fromisoformat(corner["date_installed"]) + timedelta(days=1)
        corner["off"] = datetime.fromisoformat(corner["date_removed"]) if corner["date_removed"] else datetime(2100, 1, 1)
    past_floods, past_storms, rows = defaultdict(int), defaultdict(int), []
    for start, end in storms_from(rain):
        if end > latest or start < datetime(2021, 1, 5):
            continue
        hours = [start + n * HOUR for n in range(int((end - start) / HOUR) + 1)]
        total = {name: sum(rain.get(hour, {}).get(name, 0) for hour in hours) for name in STATIONS}
        for corner in corners:
            if corner["on"] > start or corner["off"] < end + 6 * HOUR:
                continue
            if sum(total[name] * share for name, share in corner["near"].items()) < 0.2:
                continue
            name = corner["sensor_id"]
            deep = max([depth for time, depth in events[name] if start - HOUR <= time <= end + 6 * HOUR], default=0)
            rows.append((start, name, past_floods[name], past_storms[name], int(deep >= 4)))
            past_storms[name] += 1
            past_floods[name] += int(deep >= 4)
    return pd.DataFrame(rows, columns=["start", "corner", "past_floods", "past_storms", "flood"]), rain, events


def check(table, score, share=0.2):
    """Per storm: pick the top share of corners. Ties are split fairly instead of at random."""
    caught, everything = {}, {}
    for start, group in table.assign(score=score).groupby("start"):
        if group["flood"].sum() == 0:
            continue
        spots = max(1, round(len(group) * share))
        found = 0
        for _, tied in reversed(list(group.groupby("score"))):
            take = min(spots, len(tied))
            found += tied["flood"].sum() * take / len(tied)
            spots -= take
            if spots == 0:
                break
        caught[start], everything[start] = found, group["flood"].sum()
    return pd.Series(caught), pd.Series(everything)


def main():
    table, rain, events = rebuild()
    counts = table.groupby("corner")["flood"].sum().sort_values(ascending=False)
    print(f"1. COUNTS: {len(table):,} pairs, {table.start.nunique()} storms, {len(counts)} corners, {table.flood.sum()} floods")
    print(f"   worst fifth hold {counts.head(round(len(counts) * .2)).sum() / counts.sum():.0%}, never flooded {(counts == 0).sum()}, "
          f"5 or more {(counts >= 5).sum()} corners with {counts[counts >= 5].sum() / counts.sum():.0%}")
    year = table["start"].dt.year
    sums = {}
    print("2. LIST, ties split fairly, with different starting guesses for new corners")
    for plus, extra in ((0.3, 30), (0.1, 10), (0.3, 100), (1, 100), (0, 1), (0.02, 30)):
        line = []
        for y in (2025, 2026):
            part = table[year == y]
            sums[y] = check(part, (part.past_floods + plus) / (part.past_storms + extra))
            line.append(f"{y} {sums[y][0].sum() / sums[y][1].sum():.0%}")
        both = sum(s[0].sum() for s in sums.values()) / sum(s[1].sum() for s in sums.values())
        print(f"   (past floods + {plus}) / (past storms + {extra}): {', '.join(line)}, both {both:.0%}")
    for y in (2025, 2026):
        part = table[year == y]
        caught, everything = check(part, part.past_floods)
        print(f"   just counting past floods, {y}: {caught.sum() / everything.sum():.0%}")

    print("3. DO FLOODS LINE UP WITH RAIN? Rain in the hours around the start of each inland flood of 4 inches or more")
    inland, lags = set(table["corner"]), defaultdict(list)
    for name in inland:
        for time, depth in events[name]:
            if depth >= 4 and time > datetime(2021, 1, 5):
                hour = time.replace(minute=0, second=0, microsecond=0)
                for lag in range(-8, 9):
                    lags[lag].append(max(rain.get(hour + lag * HOUR, {}).values(), default=0))
    print("   " + "  ".join(f"{lag:+d}h {np.mean(values):.2f}" for lag, values in sorted(lags.items())))

    print("4. SAME FLOOD COUNTED TWICE?", table.duplicated(["start", "corner"]).sum(), "repeated pairs")

    print("5. DOES IT MATCH THE TABLE THE MODELS USED?")
    old = pd.read_pickle("data/clean/table_all.pkl")
    joined = old.merge(table, left_on=["start", "sensor_id"], right_on=["start", "corner"], how="outer", suffixes=("", "_new"), indicator=True)
    same = joined[joined["_merge"] == "both"]
    print(f"   pairs in both {len(same):,}, only in one {(joined['_merge'] != 'both').sum()}, flood labels that differ {(same.flood != same.flood_new).sum()}, "
          f"flood histories that differ {(same.past_floods != same.past_floods_new).sum()}")

    print("6. ARE THE RANGES HONEST? Redraw storms only, then storms and corners together")
    random = np.random.default_rng(5)
    old["year"] = old["start"].dt.year
    saved = {2025: pd.read_pickle("data/clean/year_test.pkl"), 2026: pd.read_pickle("data/clean/history_test.pkl")}
    methods = [("list", "LIST past floods"), ("no history", "boosted trees"), ("no history", "blend of three"), ("no history", "transformer network"),
               ("with history", "blend of three"), ("with history", "boosted trees"),
               ("with history", "random forest"), ("with history", "transformer network"), ("best case", "blend of three"), ("best case", "random forest"),
               ("best case", "similar streets")]
    floods = []
    for y, results in saved.items():
        part = old[old["year"] == y].reset_index(drop=True)
        for version, model in methods:
            if version == "list":
                value = part["past_rate"].values
            else:
                value = results[(results.version == version) & (results.model == model)].iloc[0]["guess"]
            ranked = pd.Series(value + np.random.default_rng(7).random(len(part)) * 1e-9).groupby(part["storm"]).rank(ascending=False)
            part[version + " " + model] = ranked <= part.groupby("storm")["flood"].transform(lambda v: max(1, round(len(v) * .2)))
        floods.append(part[part["flood"] == 1])
    floods = pd.concat(floods)
    storm_code, corner_code = pd.factorize(floods["storm"])[0], pd.factorize(floods["sensor_id"])[0]
    storm_year = floods.groupby(storm_code)["year"].first().values
    list_hit = floods["list LIST past floods"].values
    for version, model in methods[1:]:
        gap = list_hit.astype(float) - floods[version + " " + model].values
        text = []
        for with_corners in (False, True):
            draws = []
            for _ in range(3000):
                weight = np.zeros(len(storm_year))
                for y in (2025, 2026):
                    own = np.flatnonzero(storm_year == y)
                    weight[own] = np.bincount(random.integers(0, len(own), len(own)), minlength=len(own))
                w = weight[storm_code]
                if with_corners:
                    n = corner_code.max() + 1
                    w = w * np.bincount(random.integers(0, n, n), minlength=n)[corner_code]
                draws.append((gap * w).sum() / w.sum())
            low, high = np.percentile(draws, [2.5, 97.5]) * 100
            text.append(f"{low:+.0f} to {high:+.0f}")
        print(f"   list minus {version + ' ' + model:32} {gap.mean() * 100:+.0f} points   storms only {text[0]:12}  storms and corners {text[1]}")


if __name__ == "__main__":
    main()
