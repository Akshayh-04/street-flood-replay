"""Is the radar win fair? Split what is known BEFORE a storm from what is known DURING it."""
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from experiments import CALLS, SEED, caught_in_top, make_model
from radar_test import PLACE, RADAR, average_score, rate, split_again

warnings.filterwarnings("ignore")
SEEDS = range(200, 208)
LIVE = ["radar_peak_15m"]


def before_storm(table, columns, seed):
    """Learn from radar, then score every corner as if the same typical heavy storm hit all of them."""
    copy = split_again(table, seed)
    typical = copy.loc[copy["flood"] == 1, RADAR].median()
    scores = np.zeros(len(copy))
    for a in range(5):
        for b in range(5):
            test = (copy["sensor_id_fold"] == a) & (copy["storm_fold"] == b)
            train = (copy["sensor_id_fold"] != a) & (copy["storm_fold"] != b)
            model = make_model("trees").fit(copy.loc[train, RADAR + columns], copy.loc[train, "flood"])
            same_rain = copy.loc[test, RADAR + columns].copy()
            for name in RADAR:
                same_rain[name] = typical[name]
            scores[test] = model.predict_proba(same_rain)[:, 1]
    return caught_in_top(copy, scores)


def average(parts):
    total = parts[0].copy()
    total["caught"] = sum(part["caught"] for part in parts) / len(parts)
    return total


def gap(first, second):
    random = np.random.default_rng(SEED)
    values = []
    for _ in range(3000):
        pick = random.integers(0, len(first), len(first))
        values.append((first["caught"].values[pick].sum() - second["caught"].values[pick].sum())
                      / first["all"].values[pick].sum())
    low, high = np.percentile(values, [2.5, 97.5])
    return f"{rate(first) - rate(second):+.1%} ({low:+.1%} to {high:+.1%})"


table = pd.read_csv("data/clean/table_radar.csv", parse_dates=["start"])
calls = caught_in_top(table, table["flood_calls_year"].values)

print("KNOWN BEFORE THE STORM (floods found in top 20%)")
print(f"  311 flood calls alone: {rate(calls):.1%}")
for name, columns in (("land + city map", PLACE), ("land + map + 311", PLACE + CALLS)):
    result = average(Parallel(n_jobs=4)(delayed(before_storm)(table, columns, seed) for seed in SEEDS))
    print(f"  {name}: {rate(result):.1%}   lead over 311 calls {gap(result, calls)}")

print("KNOWN DURING THE STORM (radar)")
during = {}
for name, columns in (("radar only", RADAR), ("radar + 311 calls", RADAR + CALLS), ("radar + land + map", RADAR + PLACE),
                      ("radar + everything", RADAR + PLACE + CALLS), ("live 15-min radar + land + map", LIVE + PLACE)):
    during[name] = average([caught for _, caught in average_score(table, columns, SEEDS)])
    print(f"  {name}: {rate(during[name]):.1%}")
print("  land + map adds to radar:", gap(during["radar + land + map"], during["radar only"]))
print("  land + map vs 311, both with radar:", gap(during["radar + land + map"], during["radar + 311 calls"]))
