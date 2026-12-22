"""Print the contest results with ranges."""
import glob
import numpy as np
import pandas as pd

every = pd.concat(pd.read_pickle(path) for path in glob.glob("data/clean/contest_*.pkl"))
for setting, group in every.groupby("setting"):
    print(f"\n{setting}   ({group.seed.nunique()} split(s))   in-storm = floods in the top 20% of corners each storm; overall = top 5% of all corner-storms")
    base = "RULE past floods here" if setting == "before-old" else "RULE 311 flood calls"
    caught = {name: np.mean(np.stack(part["caught"].values), axis=0) for name, part in group.groupby("model")}
    total = group["all"].iloc[0]
    table = group.groupby("model")[["auc", "precision", "in_storm", "overall5"]].mean().sort_values("in_storm", ascending=False)
    random = np.random.default_rng(1)
    picks = random.integers(0, len(total), (3000, len(total)))
    for name, row in table.iterrows():
        gap = ((caught[name] - caught[base])[picks].sum(axis=1) / total[picks].sum(axis=1))
        low, high = np.percentile(gap, [2.5, 97.5])
        print(f"   {name:24} AUC {row.auc:.2f}  precision {row.precision:.3f}  in-storm {row.in_storm:.0%}  overall {row.overall5:.0%}"
              f"  | against {base[5:]}: {row.in_storm - table.in_storm[base]:+.0%} ({low:+.0%} to {high:+.0%})")
