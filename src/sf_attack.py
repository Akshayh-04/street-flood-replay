"""Try to break the San Francisco findings."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sf_build import to_meters

calls = pd.read_csv("data/clean/sf_calls.csv", parse_dates=["day"])
days = pd.read_csv("data/clean/sf_days.csv", parse_dates=["day"], index_col="day")
squares = pd.read_csv("data/clean/sf_ranked.csv")

print("A. Does the leaf signal grow in fall? (same block compared with itself)")
calls["fall"] = calls["day"].dt.month.isin([10, 11, 12])
calls["late"] = calls["day"].dt.month.isin([1, 2, 3, 4])
for kind in ("rainy", "dry"):
    part = calls[calls[kind]]
    counts = pd.DataFrame({name: part[part[name]].groupby("square")["day"].nunique() for name in ("fall", "late")})
    data = squares.merge(counts.fillna(0), left_on="square", right_index=True)
    data["total"] = data["fall"] + data["late"]
    data = data[data["total"] > 0]
    x = pd.DataFrame({"leaf": data["leaf_drop_share"] / 0.45, "trees": np.log1p(data["trees"]) / 2,
                      "low": data["below_250m"] / 8})
    groups = (data["x"] // 500).astype(int) * 1000 + (data["y"] // 500).astype(int)
    fit = sm.GLM(data[["fall", "late"]], sm.add_constant(x), family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": groups.values})
    low, high = np.exp(fit.conf_int().loc["leaf"])
    print(f"   {kind}: fall-to-spring odds x{np.exp(fit.params['leaf']):.2f} ({low:.2f} to {high:.2f}) on leafy blocks")

print("B. Fall effect with other rain cutoffs, months and without the biggest day")
for cut, months, skip in ((0.25, [10, 11, 12], None), (0.5, [10, 11, 12], None), (0.25, [10, 11], None),
                          (0.25, [10, 11, 12], "2026-11-18")):
    wet = days[(days["rain"] >= cut) & days.index.month.isin([10, 11, 12, 1, 2, 3, 4])].copy()
    if skip:
        wet = wet.drop(pd.Timestamp(skip))
    wet["fall"] = wet.index.month.isin(months).astype(int)
    wet["yesterday"] = np.log(wet["rain_yesterday"] + 0.05)
    fit = smf.glm("calls ~ np.log(rain) + np.log(peak_hour) + yesterday + C(winter) + fall", wet,
                  family=sm.families.NegativeBinomial(alpha=0.5)).fit(
        cov_type="cluster", cov_kwds={"groups": wet.index.to_period("M").astype(str).astype("category").codes})
    low, high = np.exp(fit.conf_int().loc["fall"])
    print(f"   {cut} inches, fall={months}, skip={skip}: x{np.exp(fit.params['fall']):.2f} ({low:.2f} to {high:.2f})")

dry = days[(days["rain"] < 0.01) & (days["rain_yesterday"] < 0.01) & days.index.month.isin([10, 11, 12, 1, 2, 3, 4])].copy()
dry["fall"] = dry.index.month.isin([10, 11, 12]).astype(int)
fit = smf.glm("calls ~ C(winter) + fall", dry, family=sm.families.NegativeBinomial(alpha=0.5)).fit(
    cov_type="cluster", cov_kwds={"groups": dry.index.to_period("M").astype(str).astype("category").codes})
low, high = np.exp(fit.conf_int().loc["fall"])
print(f"   dry days, false-alarm check: x{np.exp(fit.params['fall']):.2f} ({low:.2f} to {high:.2f})")

print("C. Are the worst blocks one address calling again and again?")
address = pd.read_csv("data/raw/sf/addresses.csv", parse_dates=["requested_datetime"])
address = to_meters(address[address["lat"].between(37.7, 37.84)].copy(), "long", "lat")
address["square"] = ((4186000 - address["y"]) // 100 * 140 + (address["x"] - 542000) // 100).astype(int)
address["day"] = address["requested_datetime"].dt.normalize()
rainy_days = set(calls.loc[calls["rainy"], "day"])
address = address[address["day"].isin(rainy_days)]
rows = []
for item in squares.sort_values("rainy", ascending=False).head(100).itertuples():
    part = address[address["square"] == item.square]
    by_place = part.groupby("address")["day"].nunique().sort_values(ascending=False)
    rows.append((item.rainy, len(by_place), by_place.iloc[0] / part["day"].nunique(), part["day"].nunique(),
                 by_place.index[0].split(",")[0]))
top = pd.DataFrame(rows, columns=["storm_days", "addresses", "share_from_top_address", "check", "most_common_place"])
print(top.head(15).round(2).to_string(index=False))
top.drop(columns="check").to_csv("data/clean/sf_top_blocks.csv", index=False)
print("   top 100 blocks: median addresses", top.addresses.median(), "| blocks where one address is over half:",
      (top.share_from_top_address > 0.5).sum())
