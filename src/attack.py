"""Try to break the main result."""
import numpy as np
from joblib import Parallel, delayed
from experiments import (load, predict_unseen, caught_in_top, ratio_range, make_model,
                         RAIN, LAND, CITY_MAP, SEED)

BEST = RAIN + LAND + CITY_MAP
PLACE = LAND + CITY_MAP


def rate(caught):
    return caught["caught"].sum() / caught["all"].sum()


def shuffled_places(table, seed):
    """Swap the land and map facts between corners. A real signal should disappear."""
    places = table.groupby("sensor_id")[PLACE].first()
    mixed = places.sample(frac=1, random_state=seed)
    mixed.index = places.index
    fake = table.drop(columns=PLACE).merge(mixed, left_on="sensor_id", right_index=True).loc[table.index]
    return rate(caught_in_top(fake, predict_unseen(fake, BEST, "trees")))


def paired_gap(first, second):
    random = np.random.default_rng(SEED)
    gaps = []
    for _ in range(2000):
        pick = random.integers(0, len(first), len(first))
        gaps.append(rate(first.iloc[pick]) - rate(second.iloc[pick]))
    low, high = np.percentile(gaps, [2.5, 97.5])
    return f"{rate(first) - rate(second):+.0%} ({low:+.0%} to {high:+.0%})"


table = load()
scores = predict_unseen(table, BEST, "trees")
model = caught_in_top(table, scores)
print("model:", ratio_range(model))
for name in ("clog_calls_year", "flood_calls_year", "map_moderate_share_100m", "bowl_depth_m"):
    print("  gap over", name, paired_gap(model, caught_in_top(table, table[name].values)))

fakes = Parallel(n_jobs=4)(delayed(shuffled_places)(table, seed) for seed in range(12))
print("fake places:", " ".join(f"{value:.0%}" for value in sorted(fakes)), " real:", f"{rate(model):.0%}")

print("different random splits:", end=" ")
def resplit(seed):
    random = np.random.default_rng(seed)
    copy = table.copy()
    for column in ("sensor_id", "storm"):
        names = copy[column].unique()
        copy[column + "_fold"] = copy[column].map(dict(zip(names, random.permutation(len(names)) % 5)))
    return rate(caught_in_top(copy, predict_unseen(copy, BEST, "trees")))
print(" ".join(f"{v:.0%}" for v in sorted(Parallel(n_jobs=4)(delayed(resplit)(s) for s in range(100, 108)))))

print("train before 2026, test on 2026 storms at new corners:")
late = table["start"].dt.year == 2026
future = np.zeros(len(table))
for fold in range(5):
    train = ~late & (table["sensor_id_fold"] != fold)
    test = late & (table["sensor_id_fold"] == fold)
    future[test] = make_model("trees").fit(table.loc[train, BEST], table.loc[train, "flood"]).predict_proba(
        table.loc[test, BEST])[:, 1]
print("  floods:", table[late].flood.sum(), " found:", ratio_range(caught_in_top(table[late], future[late])))

for inches in (2, 8):
    copy = table.assign(flood=(table["max_depth"] >= inches).astype(int))
    print(f"flood means {inches}+ inches ({copy.flood.sum()} floods):",
          ratio_range(caught_in_top(copy, predict_unseen(copy, BEST, "trees"))))

floods = table[table.flood == 1]
print("floods where gauges showed under 0.5 in/hour:", f"{(floods.rain_peak_1h < 0.5).mean():.0%}")
counts = floods.sensor_id.value_counts()
print("share of floods at the 20 worst corners:", f"{counts.head(20).sum() / len(floods):.0%}")
