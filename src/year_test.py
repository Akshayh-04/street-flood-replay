"""Does the 2026 result hold in 2025? Same models, same settings, trained on storms before 2025 and tested on 2025.

Also checks for memorising (score on the training storms) and for leaks (train on shuffled answers).
Run history_test.py first: the 2026 scores come from there.
"""
import sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from contest import one_split, radar_series
from history_test import VERSIONS, score

BLEND = ("boosted trees", "logistic", "transformer network")


def main():
    table = pd.read_pickle("data/clean/table_all.pkl")
    year, y = table["start"].dt.year.values, table["flood"].values
    forecast = np.load("data/clean/forecast_series.npy")
    before = year < 2026
    shuffled = y.copy()
    shuffled[before] = np.random.default_rng(3).permutation(y[before])
    jobs = {version: (version, y, year < 2025, year == 2025) for version in VERSIONS}
    jobs["memorising"] = ("with history", y, before, before)
    jobs["shuffled answers"] = ("with history", shuffled, before, year == 2026)

    def one(version, answers, train, test):
        rain = radar_series(table) if version == "best case" else forecast
        rain = np.sqrt(np.clip(rain, 0, None)) * 2
        return one_split(table, list(dict.fromkeys(VERSIONS[version])), rain, answers, train, test)

    results = Parallel(n_jobs=5)(delayed(one)(*job) for job in jobs.values())
    rows = []
    for (name, job), found in zip(jobs.items(), results):
        part = table[job[3]].reset_index(drop=True)
        found["blend of three"] = np.mean([pd.Series(found[m]).rank(pct=True).values for m in BLEND], axis=0)
        found["LIST past floods"] = part["past_rate"].values
        found["LIST 311 flood calls"] = part["flood_calls_year"].values.astype(float)
        for model, value in found.items():
            rows.append(score(model, name, part, value))
    pd.DataFrame(rows).to_pickle("data/clean/year_test.pkl")


def both_years():
    """Line up 2025 and 2026. Each entry holds floods caught and floods in total, storm by storm."""
    first, second = pd.read_pickle("data/clean/year_test.pkl"), pd.read_pickle("data/clean/history_test.pkl")
    lists = {"LIST past floods", "LIST 311 flood calls"}
    result = []
    for version in VERSIONS:
        for _, row in first[first["version"] == version].iterrows():
            wanted = "list" if row["model"] in lists else version
            if row["model"] in lists and version != "no history":
                continue
            other = second[(second["version"] == wanted) & (second["model"] == row["model"])].iloc[0]
            result.append({"version": wanted, "model": row["model"], "caught25": row["caught"], "caught26": other["caught"],
                           "all25": row["all"], "all26": other["all"], "top25": row["overall5"], "top26": other["overall5"],
                           "auc25": row["auc"], "auc26": other["auc"]})
    return pd.DataFrame(result)


def report():
    pairs = both_years()
    base = pairs[pairs["model"] == "LIST past floods"].iloc[0]
    random = np.random.default_rng(1)
    pick25 = random.integers(0, len(base["all25"]), (3000, len(base["all25"])))
    pick26 = random.integers(0, len(base["all26"]), (3000, len(base["all26"])))
    total25, total26 = base["all25"][pick25].sum(axis=1), base["all26"][pick26].sum(axis=1)

    def spread(caught25, caught26):
        a, b = caught25[pick25].sum(axis=1), caught26[pick26].sum(axis=1)
        return [np.percentile(v, [2.5, 97.5]) for v in (a / total25, b / total26, (a + b) / (total25 + total26))]

    print(f"floods {base['all25'].sum()} + {base['all26'].sum()}, storms {len(base['all25'])} + {len(base['all26'])}")
    for _, row in pairs.iterrows():
        shares = (row["caught25"].sum() / base["all25"].sum(), row["caught26"].sum() / base["all26"].sum(),
                  (row["caught25"].sum() + row["caught26"].sum()) / (base["all25"].sum() + base["all26"].sum()))
        own = spread(row["caught25"], row["caught26"])
        gap = spread(row["caught25"] - base["caught25"], row["caught26"] - base["caught26"])
        text = "  ".join(f"{name} {s:.0%} ({o[0]:.0%} to {o[1]:.0%}) gap {g[0]:+.0%} to {g[1]:+.0%}"
                         for name, s, o, g in zip(("2025", "2026", "both"), shares, own, gap))
        print(f"{row['version']:13}{row['model']:22}{text}  AUC {row['auc25']:.2f}/{row['auc26']:.2f}  top5 {row['top25']:.0%}/{row['top26']:.0%}")
    saved = pd.read_pickle("data/clean/year_test.pkl")
    for name in ("memorising", "shuffled answers"):
        print(name, {r["model"]: round(r["in_storm"], 2) for _, r in saved[saved["version"] == name].iterrows()})


if __name__ == "__main__":
    if "report" not in sys.argv:
        main()
    report()
