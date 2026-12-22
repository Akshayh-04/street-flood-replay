"""Seven experiments. Inland sensors only. A flood means 4 inches or more on the street."""
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer
from statsmodels.discrete.conditional_models import ConditionalLogit

warnings.filterwarnings("ignore")
FLOOD_INCHES = 4
SEED = 7
RAIN = ["rain_total", "rain_peak_1h", "rain_peak_3h", "storm_hours", "rain_before_72h"]
LAND = ["elevation_m", "bowl_depth_m", "slope", "uphill_hectares", "below_100m", "below_250m", "below_1000m"]
CITY_MAP = ["map_moderate_within_20m", "map_moderate_share_100m", "map_extreme_within_20m", "map_extreme_share_100m"]
DRAINS = ["nearest_drain_m", "drains_50m", "drains_100m", "drains_250m"]
CALLS = ["flood_calls_year", "clog_calls_year", "backup_calls_year", "clog_calls_30d"]


def load():
    table = pd.read_csv("data/clean/table.csv", parse_dates=["start"])
    table = table[table["tidally_influenced"] == "No"].reset_index(drop=True)
    table["flood"] = (table["max_depth"] >= FLOOD_INCHES).astype(int)
    random = np.random.default_rng(SEED)
    for column in ("sensor_id", "storm"):
        names = table[column].unique()
        groups = dict(zip(names, random.permutation(len(names)) % 5))
        table[column + "_fold"] = table[column].map(groups)
    return table


def make_model(kind):
    if kind == "simple":
        return make_pipeline(QuantileTransformer(n_quantiles=100, output_distribution="normal"),
                             LogisticRegression(C=0.1, max_iter=2000))
    return HistGradientBoostingClassifier(max_iter=120, learning_rate=0.05, max_leaf_nodes=8,
                                          min_samples_leaf=60, l2_regularization=5, random_state=SEED)


def predict_unseen(table, columns, kind, target="flood"):
    """Score each row with a model that never saw its street corner or its storm."""
    scores = np.zeros(len(table))
    for a in range(5):
        for b in range(5):
            test = (table["sensor_id_fold"] == a) & (table["storm_fold"] == b)
            train = (table["sensor_id_fold"] != a) & (table["storm_fold"] != b)
            model = make_model(kind).fit(table.loc[train, columns], table.loc[train, target])
            scores[test] = model.predict_proba(table.loc[test, columns])[:, 1]
    return scores


def caught_in_top(table, scores, share=0.2):
    """In each storm that flooded somewhere, check the top 20% of corners. How many floods were there?"""
    work = table[["storm", "flood"]].assign(score=scores)
    work["score"] += np.random.default_rng(SEED).random(len(work)) * 1e-9
    caught = {}
    for storm, group in work.groupby("storm"):
        if group["flood"].sum() == 0:
            continue
        top = group.nlargest(max(1, round(len(group) * share)), "score")
        caught[storm] = (top["flood"].sum(), group["flood"].sum())
    return pd.DataFrame(caught, index=["caught", "all"]).T


def ratio_range(caught):
    """Average and 95% range, redrawing whole storms."""
    random = np.random.default_rng(SEED)
    values = []
    for _ in range(1000):
        pick = caught.iloc[random.integers(0, len(caught), len(caught))]
        values.append(pick["caught"].sum() / pick["all"].sum())
    low, high = np.percentile(values, [2.5, 97.5])
    return f"{caught['caught'].sum() / caught['all'].sum():.0%} ({low:.0%} to {high:.0%})"


def main():
    table = load()
    print(f"{len(table):,} rows, {table.sensor_id.nunique()} corners, {table.storm.nunique()} storms, "
          f"{table.flood.sum()} floods ({table.flood.mean():.2%}), "
          f"{table[table.flood == 1].sensor_id.nunique()} corners flooded at least once")

    print("\n1. DOES 311 SEE THE FLOODS? Any flood call within 250 m, storm start to 24h after")
    for low, high in ((0, 0.01), (0.01, 4), (4, 12), (12, 99)):
        part = table[(table.max_depth >= low) & (table.max_depth < high)]
        print(f"  depth {low} to {high} in: n={len(part):6}  had a call: {(part.called_311 > 0).mean():.1%}")

    print("\n2. HOW MUCH RAIN DOES IT TAKE? Flood rate by heaviest hour")
    bins = pd.cut(table.rain_peak_1h, [0, 0.25, 0.5, 1, 1.5, 5])
    print(table.groupby(bins, observed=True).flood.agg(["size", "sum", "mean"]).round(4).to_string())

    print("\n3. IS THE CITY'S FLOOD MAP RIGHT? Corners, storms with 0.5+ in/hour")
    heavy = table[table.rain_peak_1h >= 0.5]
    for name in ("map_moderate_within_20m", "map_extreme_within_20m"):
        both = heavy.groupby(name).agg(corners=("sensor_id", "nunique"), chances=("flood", "size"),
                                       floods=("flood", "sum"), rate=("flood", "mean"))
        flooded = heavy[heavy.flood == 1]
        print(both.round(4).to_string())
        print(f"  floods at corners the map does not mark: {(flooded[name] == 0).mean():.0%}")

    print("\n4 to 6. WHICH DATA HELPS? Scored on corners and storms never seen in training")
    sets = {"rain only": RAIN, "rain + land shape": RAIN + LAND, "rain + city map": RAIN + CITY_MAP,
            "rain + drains": RAIN + DRAINS, "rain + 311 calls": RAIN + CALLS,
            "rain + land + map": RAIN + LAND + CITY_MAP, "everything": RAIN + LAND + CITY_MAP + DRAINS + CALLS}
    scores = {}
    for kind in ("simple", "trees"):
        for name, columns in sets.items():
            result = predict_unseen(table, columns, kind)
            scores[(kind, name)] = result
            print(f"  {kind:7}{name:20} AUC {roc_auc_score(table.flood, result):.3f}  "
                  f"precision score {average_precision_score(table.flood, result):.3f}  "
                  f"found in top 20%: {ratio_range(caught_in_top(table, result))}")

    print("\n5b. SAME CORNER, SAME RAIN: does a recent clogged-drain call raise the odds?")
    test = table.assign(rain=np.log(table.rain_peak_1h + 0.05), before=table.rain_before_72h,
                        clog=(table.clog_calls_30d > 0).astype(int), long=np.log(table.rain_total))
    fit = ConditionalLogit(test.flood, test[["rain", "long", "before", "clog"]], groups=test.sensor_id).fit(disp=0)
    low, high = np.exp(np.asarray(fit.conf_int())[3])
    print(f"  odds x{np.exp(np.asarray(fit.params)[3]):.2f} (95% range {low:.2f} to {high:.2f}), "
          f"storms with a recent clog call: {test.clog.mean():.1%}")

    print("\n7. WHO SHOULD GET A VISIT BEFORE THE STORM? Check 20% of corners, floods found")
    print("  random:", "20%")
    for name, column in (("most clogged-drain calls", "clog_calls_year"), ("most flood calls", "flood_calls_year"),
                         ("city map, share nearby", "map_moderate_share_100m"), ("deepest low spot", "bowl_depth_m")):
        print(f"  {name}:", ratio_range(caught_in_top(table, table[column].values)))
    past = table.sort_values("start").groupby("sensor_id").flood.transform(lambda f: f.cumsum() - f)
    print("  past floods at that sensor:", ratio_range(caught_in_top(table, past.reindex(table.index).values)))
    keep = pd.DataFrame({f"{kind}: {name}": value for (kind, name), value in scores.items()})
    pd.concat([table[["sensor_id", "storm", "start", "flood", "max_depth"]], keep], axis=1).to_csv(
        "data/clean/predictions.csv", index=False)


if __name__ == "__main__":
    main()
