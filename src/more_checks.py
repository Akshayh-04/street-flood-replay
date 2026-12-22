"""More attacks on the results: other years, shuffled records, luck, bad labels and nearby sensors. Prints numbers, changes nothing."""
import numpy as np
import pandas as pd
from build_table import load_events
from experiments import caught_in_top

table = pd.read_pickle("data/clean/table_all.pkl")
late = (table["start"] >= "2026").values
test = table[late]
floods = table[table["flood"] == 1]


def found(part, score, share=0.2):
    result = caught_in_top(part, np.asarray(score, dtype=float), share)
    return result["caught"].sum() / result["all"].sum(), int(result["all"].sum()), len(result)


print("1. OTHER YEARS. Does the list only work in 2026?")
for year in range(2021, 2027):
    part = table[table["start"].dt.year == year]
    a, n, storms = found(part, part["past_rate"])
    b = found(part, part["flood_calls_year"])[0]
    seen = (part.loc[part["flood"] == 1, "past_floods"] > 0).mean()
    print(f"   {year}: list {a:.0%}, 311 {b:.0%}, floods {n}, storms with a flood {storms}, corners {part.sensor_id.nunique()}, "
          f"floods at a corner that had flooded before {seen:.0%}")

print("2. LUCK CHECK. Shuffle which corner owns which flood record")
random = np.random.default_rng(0)
scores = []
for _ in range(200):
    mixed = test.groupby("storm")["past_rate"].transform(lambda v: random.permutation(v.values))
    scores.append(found(test, mixed)[0])
print(f"   shuffled record finds {np.mean(scores):.0%} (middle 95%: {np.percentile(scores, 2.5):.0%} to {np.percentile(scores, 97.5):.0%})")

print("3. IS '20% OF CORNERS HAD 81% OF FLOODS' JUST SMALL NUMBERS?")
counts = table.groupby("sensor_id")["flood"].sum().sort_values(ascending=False)
top = round(len(counts) * 0.2)
print(f"   real: top 20% hold {counts.head(top).sum() / counts.sum():.0%}, never flooded {(counts == 0).sum()}")
fake, never = [], []
for _ in range(300):
    # Same storms, same number of floods in each, but every working corner is equally likely.
    owners = []
    for storm, group in table[table["storm"].isin(floods["storm"])].groupby("storm"):
        owners.extend(random.choice(group["sensor_id"].values, int(group["flood"].sum()), replace=False))
    made = pd.Series(owners).value_counts()
    fake.append(made.head(top).sum() / made.sum())
    never.append(len(counts) - len(made))
print(f"   if every corner were equally floody: top 20% would still hold {np.mean(fake):.0%} "
      f"({np.percentile(fake, 2.5):.0%} to {np.percentile(fake, 97.5):.0%}), never flooded {np.mean(never):.0f}")
old = table[~late].groupby("sensor_id")["flood"].sum()
both = test[test["sensor_id"].isin(old.index)].groupby("sensor_id")["flood"].sum()
rate = (old / table[~late].groupby("sensor_id").size()).reindex(both.index)
rank = rate.rank(ascending=False, method="first")
print(f"   honest version: worst 20% of corners before 2026 held {both[rank <= len(both) * 0.2].sum() / both.sum():.0%} of their 2026 floods")

print("4. WHERE DO THE LIST'S CATCHES COME FROM?")
work = test.assign(s=test["past_rate"] + random.random(len(test)) * 1e-9)
work["pick"] = work.groupby("storm")["s"].rank(ascending=False) <= work.groupby("storm")["s"].transform(lambda v: max(1, round(len(v) * .2)))
wet = work[work["storm"].isin(work.loc[work["flood"] == 1, "storm"])]
for name, mask in (("flooded before", wet["past_floods"] > 0), ("never flooded, under 50 storms seen", (wet["past_floods"] == 0) & (wet["past_storms"] < 50)),
                   ("never flooded, 50+ storms seen", (wet["past_floods"] == 0) & (wet["past_storms"] >= 50))):
    g = wet[mask]
    print(f"   {name}: {len(g)} corner-storms, picked {g['pick'].mean():.0%}, floods {g['flood'].sum()}, caught {(g['pick'] & (g['flood'] == 1)).sum()}")
print("   smoothing choice: " + ", ".join(f"{k}: {found(test, (test.past_floods + 0.01 * k) / (test.past_storms + k))[0]:.0%}" for k in (1, 5, 10, 30, 100, 300)),
      f"| plain count: {found(test, test.past_floods)[0]:.0%}")

print("5. BAD LABELS. Floods with almost no rain, snow season, odd shapes, double counts")
print(f"   floods with radar total under 0.1 in: {(floods.radar_total < 0.1).sum()}, under 0.25: {(floods.radar_total < 0.25).sum()} of {len(floods)}")
print(f"   with radar peak hour under 0.1 in: {(floods.radar_peak_1h < 0.1).sum()}; under 0.25: {(floods.radar_peak_1h < 0.25).sum()}")
print("   by month:", floods["start"].dt.month.value_counts().sort_index().to_dict())
events = load_events()
storms = table.groupby("storm").agg(start=("start", "first"), hours=("storm_hours", "first")).sort_values("start")
storms["end"] = storms["start"] + pd.to_timedelta(storms["hours"] - 1, unit="h")
gap = (storms["start"].shift(-1) - storms["end"]).dt.total_seconds() / 3600
print(f"   storm pairs close enough for one flood to land in both: {(gap <= 7).sum()}")
double = 0
for sensor, group in events[events.sensor_id.isin(floods.sensor_id)].groupby("sensor_id"):
    for t in group.flood_start_time:
        double += ((storms.start - pd.Timedelta(hours=1) <= t) & (t <= storms.end + pd.Timedelta(hours=6))).sum() > 1
print(f"   flood events that fall inside two storms: {double}")
inland = set(table.sensor_id)
ev = events[events.sensor_id.isin(inland) & (events.max_depth_inches >= 4)]
inside = [((storms.start - pd.Timedelta(hours=1) <= t) & (t <= storms.end + pd.Timedelta(hours=6))).any() for t in ev.flood_start_time]
print(f"   inland events of 4+ inches: {len(ev)}; outside every storm we studied: {(~np.array(inside)).sum()}")
clean = test["radar_peak_1h"] >= 0.25
part = test.assign(flood=((test["flood"] == 1) & clean).astype(int))
print(f"   list score when floods need 0.25 in/hour of radar rain: {found(part, part.past_rate)[0]:.0%} of {found(part, part.past_rate)[1]}")

print("6. PEEKING. Rows were kept only if gauges later showed 0.2 in at that corner")
everyone = table.groupby("storm")["sensor_id"].nunique()
sensors = pd.read_csv("data/clean/sensors.csv", parse_dates=["date_installed", "date_removed"])
sensors = sensors[sensors.sensor_id.isin(inland)]
share = []
for storm, row in storms[storms.start >= "2026"].iterrows():
    if storm in set(test.loc[test.flood == 1, "storm"]):
        up = ((sensors.date_installed + pd.Timedelta(days=1) <= row.start) & ~(sensors.date_removed < row.end + pd.Timedelta(hours=6))).sum()
        share.append((everyone[storm], up))
share = np.array(share)
print(f"   2026 flood storms: {share[:, 0].sum()} rows kept of {share[:, 1].sum()} working corners ({share[:, 0].sum() / share[:, 1].sum():.0%})")

print("7. NEARBY COPIES. Is a corner's record really just its neighbourhood's record?")
xy = table.groupby("sensor_id")[["x", "y"]].first()
d = np.hypot(xy.x.values[:, None] - xy.x.values, xy.y.values[:, None] - xy.y.values); np.fill_diagonal(d, 1e9)
print(f"   distance to nearest other sensor: median {np.median(d.min(axis=1)):.0f} m; within 250 m: {(d.min(axis=1) < 250).mean():.0%}")
near = pd.DataFrame(d, index=xy.index, columns=xy.index)
order = {s: near.loc[s].nsmallest(5).index for s in xy.index}
wide = test.pivot(index="storm", columns="sensor_id", values="past_rate")
other = [wide.loc[st, [c for c in order[s] if c in wide.columns]].mean() for st, s in zip(test.storm, test.sensor_id)]
other = pd.Series(other, index=test.index).fillna(test.past_rate.median())
print(f"   score using only the 5 nearest OTHER sensors' records: {found(test, other)[0]:.0%}")
