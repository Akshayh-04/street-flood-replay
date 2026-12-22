"""How well do the models do in 2026 with and without each corner's flood record?

Train on storms before 2026, test on 2026. Three versions of what the models get to see:
no history    : forecast rain, land, streets, buildings, 311 calls
with history  : the same, plus each corner's own past floods
best case     : the same as "with history", but with the rain radar measured in place of the forecast
"""
import sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, roc_auc_score
from contest import CALLS, CLUES, FORECAST, HISTORY, one_split, radar_series
from experiments import caught_in_top
from radar_test import PLACE, RADAR

VERSIONS = {"no history": FORECAST + PLACE + CLUES + CALLS,
            "with history": FORECAST + PLACE + CLUES + CALLS + HISTORY,
            "best case": RADAR + PLACE + CLUES + CALLS + HISTORY}


def score(name, version, part, value):
    caught = caught_in_top(part, value)
    top = value >= np.quantile(value, 0.95)
    return {"version": version, "model": name, "auc": roc_auc_score(part["flood"], value),
            "precision": average_precision_score(part["flood"], value),
            "in_storm": caught["caught"].sum() / caught["all"].sum(),
            "overall5": part["flood"][top].sum() / part["flood"].sum(), "right5": part["flood"][top].mean(),
            "caught": caught["caught"].values, "all": caught["all"].values, "guess": value.astype("float32")}


def main():
    table = pd.read_pickle("data/clean/table_all.pkl")
    y = table["flood"].values
    train, test = (table["start"] < "2026-01-01").values, (table["start"] >= "2026-01-01").values
    part = table[test].reset_index(drop=True)
    forecast = np.load("data/clean/forecast_series.npy")
    series = {"no history": forecast, "with history": forecast, "best case": radar_series(table)}
    jobs = []
    for version, columns in VERSIONS.items():
        rain = np.sqrt(np.clip(series[version], 0, None)) * 2
        jobs.append(delayed(one_split)(table, list(dict.fromkeys(columns)), rain, y, train, test))
    rows = []
    for version, found in zip(VERSIONS, Parallel(n_jobs=3)(jobs)):
        ranks = [pd.Series(found[name]).rank(pct=True).values for name in ("boosted trees", "logistic", "transformer network")]
        found["blend of three"] = np.mean(ranks, axis=0)
        for name, value in found.items():
            rows.append(score(name, version, part, value))
    rows.append(score("LIST past floods", "list", part, part["past_rate"].values))
    rows.append(score("LIST 311 flood calls", "list", part, part["flood_calls_year"].values.astype(float)))
    rows.append(score("LIST x measured rain", "list", part, (part["radar_peak_15m"].fillna(0) * part["past_rate"]).values))
    rows.append(score("LIST x forecast rain", "list", part, (part["fc_peak_nearby"].fillna(0) * part["past_rate"]).values))
    rows.append(score("measured rain only", "list", part, part["radar_peak_15m"].fillna(0).values))
    pd.DataFrame(rows).to_pickle("data/clean/history_test.pkl")


def report():
    results = pd.read_pickle("data/clean/history_test.pkl")
    base = results[results["model"] == "LIST past floods"].iloc[0]
    picks = np.random.default_rng(1).integers(0, len(base["all"]), (3000, len(base["all"])))
    total = base["all"][picks].sum(axis=1)
    print(f"{len(base['guess']):,} corner-storms, {base['all'].sum()} floods, {len(base['all'])} storms with a flood")
    print(f"always answering 'dry' is right {1 - base['all'].sum() / len(base['guess']):.1%} of the time")
    for version, group in results.groupby("version", sort=False):
        print(f"\n{version}")
        for _, row in group.sort_values("in_storm", ascending=False).iterrows():
            share = np.percentile(row["caught"][picks].sum(axis=1) / total, [2.5, 97.5])
            gap = np.percentile((row["caught"] - base["caught"])[picks].sum(axis=1) / total, [2.5, 97.5])
            print(f"   {row['model']:22} top 20% of corners finds {row['in_storm']:.0%} ({share[0]:.0%} to {share[1]:.0%})  AUC {row['auc']:.2f}"
                  f"  precision {row['precision']:.3f}  riskiest 5% finds {row['overall5']:.0%}, {row['right5']:.0%} of flags right"
                  f"  gap to list {row['in_storm'] - base['in_storm']:+.0%} ({gap[0]:+.0%} to {gap[1]:+.0%})")


if __name__ == "__main__":
    if "report" not in sys.argv:
        main()
    report()
