"""Did the models only tie because they were badly set up? Give them a fair search for better settings.

For each test year, 51 setups are compared on the two years BEFORE it. The winner is then graded once on the test year.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import QuantileTransformer
from contest import CALLS, CLUES, FORECAST, HISTORY
from experiments import caught_in_top
from radar_test import PLACE

FACTS = {"everything": FORECAST + PLACE + CLUES + CALLS + HISTORY, "record and place": PLACE + CALLS + HISTORY,
         "record and forecast": FORECAST + HISTORY}


def setups():
    result = []
    for facts in FACTS:
        for strength in (0.001, 0.01, 0.05, 0.5, 5):
            result.append((facts, "logistic", (strength,)))
        for leaves in (3, 8, 16):
            for rounds, speed in ((60, 0.05), (120, 0.05), (400, 0.02)):
                result.append((facts, "boosted trees", (leaves, rounds, speed)))
        for leaf in (5, 15, 50):
            result.append((facts, "random forest", (leaf,)))
    return result


def build(kind, setting, seed=1):
    if kind == "logistic":
        return LogisticRegression(C=setting[0], max_iter=3000)
    if kind == "random forest":
        return RandomForestClassifier(200, min_samples_leaf=setting[0], max_features=0.3, random_state=seed)
    return HistGradientBoostingClassifier(max_leaf_nodes=setting[0], max_iter=setting[1], learning_rate=setting[2], min_samples_leaf=60,
                                          l2_regularization=10, max_features=0.5, random_state=seed)


def grade(table, setup, year, seed=1):
    facts, kind, setting = setup
    columns = list(dict.fromkeys(FACTS[facts]))
    train, test = table["start"].dt.year < year, table["start"].dt.year == year
    middle = table.loc[train, columns].median()
    scale = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=0)
    x = np.clip(scale.fit_transform(table.loc[train, columns].fillna(middle)), -3, 3)
    x_new = np.clip(scale.transform(table.loc[test, columns].fillna(middle)), -3, 3)
    guess = build(kind, setting, seed).fit(x, table.loc[train, "flood"]).predict_proba(x_new)[:, 1]
    found = caught_in_top(table[test].reset_index(drop=True), guess)
    return found["caught"].sum(), found["all"].sum()


def main():
    table = pd.read_pickle("data/clean/table_all.pkl")
    names, years = setups(), (2023, 2024, 2025, 2026)
    jobs = [(setup, year) for setup in names for year in years]
    done = Parallel(n_jobs=6)(delayed(grade)(table, setup, year) for setup, year in jobs)
    scores = {job: result for job, result in zip(jobs, done)}
    plain = {}
    for year in years:
        part = table[table["start"].dt.year == year].reset_index(drop=True)
        found = caught_in_top(part, part["past_rate"].values)
        plain[year] = (found["caught"].sum(), found["all"].sum())

    def share(source, wanted):
        return sum(source[y][0] for y in wanted) / sum(source[y][1] for y in wanted)

    by_setup = {setup: {year: scores[(setup, year)] for year in years} for setup in names}
    print(f"{len(names)} setups")
    total = 0
    for test in (2025, 2026):
        before = (test - 2, test - 1)
        best = max(names, key=lambda s: share(by_setup[s], before))
        total += by_setup[best][test][0]
        lucky = max(names, key=lambda s: by_setup[s][test][0])
        print(f"{test}: winner on {before} was {best} at {share(by_setup[best], before):.0%} (list {share(plain, before):.0%}). "
              f"Graded on {test}: {share(by_setup[best], [test]):.0%}, list {share(plain, [test]):.0%}")
        print(f"      best possible if we cheated and picked after seeing {test}: {share(by_setup[lucky], [test]):.0%} {lucky}")
    print(f"tuned model, both years {total / (plain[2025][1] + plain[2026][1]):.0%}, list {share(plain, (2025, 2026)):.0%}")
    both = sorted(share(by_setup[s], (2025, 2026)) for s in names)
    print(f"all setups, both years: lowest {both[0]:.0%}, middle {np.median(both):.0%}, highest {both[-1]:.0%}")
    for kind, setting in (("boosted trees", (8, 120, 0.05)), ("random forest", (15,))):
        runs = Parallel(n_jobs=6)(delayed(grade)(table, ("everything", kind, setting), y, seed) for seed in range(6) for y in (2025, 2026))
        shares = [(runs[i][0] + runs[i + 1][0]) / 322 for i in range(0, 12, 2)]
        print(f"same {kind}, 6 random starts: {min(shares):.0%} to {max(shares):.0%}")


if __name__ == "__main__":
    main()
