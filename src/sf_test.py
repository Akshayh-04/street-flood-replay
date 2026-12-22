"""San Francisco: where does it flood again and again, when, and what do those blocks share?"""
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings("ignore")
# Winters named by the year they end in, from NOAA's ONI table. 2027 is only part way through.
# 2015 and 2019 were weak. 2020 was borderline and is left out.
EL_NINO = [2010, 2015, 2016, 2019, 2024, 2027]
LAND = ["below_250m", "bowl_depth", "uphill_hectares", "steepness", "elevation", "city_flood_zone"]
STREET = ["drains", "trees", "leaf_drop_share", "sweeps_a_month"]
SPLIT = pd.Timestamp("2019-07-01")


def storm_days(calls, squares, kind, after=None, before=None):
    """Count different days with a call, so ten calls about one puddle count once."""
    part = calls[calls[kind]]
    if after is not None:
        part = part[part["day"] >= after]
    if before is not None:
        part = part[part["day"] < before]
    return part.groupby("square")["day"].nunique().reindex(squares["square"], fill_value=0).values


def seasons(days):
    wet = days[(days["rain"] >= 0.25)].copy()
    wet["log_rain"], wet["log_peak"] = np.log(wet["rain"]), np.log(wet["peak_hour"])
    wet["log_yesterday"] = np.log(wet["rain_yesterday"] + 0.05)
    wet["season"] = np.where(wet.index.month.isin([9, 10, 11, 12]), "fall", "rest")
    wet["el_nino"] = wet["winter"].isin(EL_NINO).astype(int)
    print("\n2. WHEN: same rain, different season (days with 0.25 inches or more)")
    base = "calls ~ log_rain + log_peak + log_yesterday"
    wet["fall"] = (wet["season"] == "fall").astype(int)
    wet["five_inches_before"] = wet["season_rain_before"] / 5
    for name, column in (("fall (Sep to Dec) against the rest of the year", "fall"),
                         ("each extra 5 inches already fallen this season", "five_inches_before")):
        fit = smf.glm(base + " + C(winter) + " + column, wet, family=sm.families.NegativeBinomial(alpha=0.5)).fit(
            cov_type="cluster", cov_kwds={"groups": wet.index.to_period("M").astype(str).astype("category").codes})
        low, high = np.exp(fit.conf_int().loc[column])
        print(f"   {name}: calls x{np.exp(fit.params[column]):.2f} ({low:.2f} to {high:.2f})")
    print("\n3. EL NINO WINTERS against others (2027 left out, unfinished)")
    full = days[(days["winter"] < 2027)]
    table = full.groupby("winter").agg(rain=("rain", "sum"), heavy_days=("rain", lambda x: (x >= 1).sum()),
                                       wet_day_calls=("calls", lambda x: x[full.loc[x.index, "rain"] >= 0.25].sum()))
    table["el_nino"] = table.index.isin(EL_NINO)
    print(table.groupby("el_nino").agg(["mean", "min", "max"]).round(1).T.to_string())
    fit = smf.glm(base + " + winter + el_nino", wet[wet["winter"] < 2027], family=sm.families.NegativeBinomial(alpha=0.5)).fit(
        cov_type="cluster", cov_kwds={"groups": wet.loc[wet["winter"] < 2027, "winter"].values})
    low, high = np.exp(fit.conf_int().loc["el_nino"])
    print(f"   calls for the same rain in El Nino winters: x{np.exp(fit.params['el_nino']):.2f} ({low:.2f} to {high:.2f})")


def shared_traits(squares):
    print("\n4. WHAT THEY SHARE: change in storm days from a typical-low to a typical-high block")
    print("   (after allowing for how often people there call 311; dry-day calls are the false-alarm check)")
    data = pd.DataFrame({"habit": np.log(squares["other_311_calls"])})
    for name in LAND + STREET:
        value = squares[name]
        if name in ("bowl_depth", "uphill_hectares", "drains", "trees", "sweeps_a_month"):
            value = np.log1p(value)
        spread = value.quantile(0.9) - value.quantile(0.1)
        data[name] = value / (spread if spread > 0 else 1)
    blocks = (squares["x"] // 500).astype(int) * 1000 + (squares["y"] // 500).astype(int)
    results = {}
    for kind in ("rainy", "dry"):
        fit = sm.GLM(squares[kind], sm.add_constant(data), family=sm.families.Poisson()).fit(
            cov_type="cluster", cov_kwds={"groups": blocks.values})
        results[kind] = pd.concat([np.exp(fit.params), np.exp(fit.conf_int())], axis=1)
    for name in LAND + STREET + ["habit"]:
        text = "   ".join(f"{kind} x{results[kind].loc[name].iloc[0]:.2f} ({results[kind].loc[name].iloc[1]:.2f} to "
                          f"{results[kind].loc[name].iloc[2]:.2f})" for kind in results)
        print(f"   {name:16} {text}")


def predict(squares):
    print("\n5. PREDICTION: use calls before July 2019, find storm days after it")
    generator = np.random.default_rng(7)
    area = (squares["x"] // 1000).astype(int) * 1000 + (squares["y"] // 1000).astype(int)
    names = area.unique()
    generator.shuffle(names)
    fold = area.map({name: number % 5 for number, name in enumerate(names)})
    scores = {"other 311 calls (who complains)": squares["other_311_calls"].values,
              "city flood zone, then complainers": squares["city_flood_zone"].values * 1e6 + squares["other_311_calls"].values,
              "past flood storm days": squares["rainy_before"].values + squares["other_311_calls"].values / 1e6}
    sets = {"land + street + complainers": LAND + STREET + ["other_311_calls"],
            "same, plus past floods": LAND + STREET + ["other_311_calls", "rainy_before", "dry_before"],
            "past floods + complainers model": ["other_311_calls", "rainy_before", "dry_before"]}
    for name, columns in sets.items():
        guess = np.zeros(len(squares))
        for number in range(5):
            train = (fold != number).values
            # Learn how 2014-19 floods follow from what was known by 2014, then move forward in time.
            known = squares[columns].copy()
            if "rainy_before" in columns:
                known["rainy_before"], known["dry_before"] = squares["rainy_early"] * 2, squares["dry_early"] * 2
            model = HistGradientBoostingRegressor(loss="poisson", max_iter=120, learning_rate=0.05,
                                                  max_leaf_nodes=8, min_samples_leaf=60, random_state=1)
            model.fit(known[train], squares.loc[train, "rainy_middle"])
            guess[~train] = model.predict(squares.loc[~train, columns])
        scores[name] = guess
    actual = squares["rainy_after"].values
    repeat = actual >= 4
    print(f"   {repeat.sum()} blocks flooded on 4+ different days after July 2019. Checking 5% of blocks finds:")
    count = len(squares) // 20
    inside = {}
    for name, score in scores.items():
        order = np.argsort(-score, kind="stable")[:count]
        inside[name] = np.isin(np.arange(len(squares)), order)
        print(f"   {name:36} {actual[inside[name]].sum() / actual.sum():.1%} of storm days, "
              f"{repeat[inside[name]].sum() / repeat.sum():.1%} of repeat blocks")
    for first, second in (("same, plus past floods", "past flood storm days"),
                          ("land + street + complainers", "other 311 calls (who complains)")):
        differences = []
        groups = [np.flatnonzero(area.values == name) for name in names]
        for _ in range(2000):
            pick = np.concatenate([groups[i] for i in generator.integers(0, len(groups), len(groups))])
            differences.append((actual[pick] * (inside[first][pick].astype(int) - inside[second][pick])).sum() / actual[pick].sum())
        low, high = np.percentile(differences, [2.5, 97.5])
        print(f"   {first} minus {second}: {low:+.1%} to {high:+.1%}")


def main():
    calls = pd.read_csv("data/clean/sf_calls.csv", parse_dates=["day"])
    days = pd.read_csv("data/clean/sf_days.csv", parse_dates=["day"], index_col="day")
    squares = pd.read_csv("data/clean/sf_squares.csv")
    middle = pd.Timestamp("2014-01-01")
    for kind in ("rainy", "dry"):
        squares[kind] = storm_days(calls, squares, kind)
        squares[kind + "_before"] = storm_days(calls, squares, kind, before=SPLIT)
        squares[kind + "_after"] = storm_days(calls, squares, kind, after=SPLIT)
        squares[kind + "_early"] = storm_days(calls, squares, kind, before=middle)
        squares[kind + "_middle"] = storm_days(calls, squares, kind, after=middle, before=SPLIT)

    print("1. WHERE")
    ordered = np.sort(squares["rainy"].values)[::-1]
    print(f"   {(ordered == 0).mean():.0%} of blocks never had a rainy-day flood call. "
          f"{(ordered >= 10).sum()} blocks had them on 10+ days.")
    print(f"   Top 1% of blocks hold {ordered[:len(ordered) // 100].sum() / ordered.sum():.0%}, "
          f"top 5% hold {ordered[:len(ordered) // 20].sum() / ordered.sum():.0%}.")
    lucky = np.sort(np.random.default_rng(1).poisson(
        squares["other_311_calls"] / squares["other_311_calls"].sum() * ordered.sum()))[::-1]
    print(f"   If floods only followed who complains: top 1% would hold {lucky[:len(lucky) // 100].sum() / lucky.sum():.0%}")
    seasons(days)
    shared_traits(squares)
    predict(squares)
    squares.to_csv("data/clean/sf_ranked.csv", index=False)
    print("\nTOP BLOCKS")
    show = ["square", "x", "y", "rainy", "rainy_before", "rainy_after", "dry", "city_flood_zone", "below_250m", "drains", "trees"]
    print(squares.sort_values("rainy", ascending=False)[show].head(20).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
