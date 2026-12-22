"""Extra checks for the paper: does "check the corners that flooded before" survive other reasonable choices?"""
import numpy as np
import pandas as pd
from experiments import caught_in_top


def share_caught(table, score, share=0.2):
    found = caught_in_top(table, score, share)
    return found["caught"].sum() / found["all"].sum(), found


def past_rate(table, inches):
    """Floods so far at this corner, counted only from storms before this one, pulled toward the city average."""
    work = table.assign(hit=(table["max_depth"].fillna(0) >= inches).astype(int)).sort_values("start")
    before = work.groupby("sensor_id")["hit"].cumsum() - work["hit"]
    storms = work.groupby("sensor_id").cumcount()
    average = work.loc[work["start"] < "2026", "hit"].mean()
    return ((before + 20 * average) / (storms + 20)).reindex(table.index), work["hit"].reindex(table.index)


def main():
    table = pd.read_pickle("data/clean/table_all.pkl")
    late = (table["start"] >= "2026").values
    print("share of corners checked, 2026 floods found by the past-flood list")
    for share in (0.05, 0.1, 0.2, 0.3):
        print(f"   {share:.0%}: {share_caught(table[late], table.loc[late, 'past_rate'].values, share)[0]:.0%}")
    print("other flood depths, 20% of corners checked")
    for inches in (2, 4, 6, 12):
        rate, hit = past_rate(table, inches)
        work = table.assign(flood=hit)
        print(f"   {inches} inches: {share_caught(work[late], rate[late].values)[0]:.0%} of {hit[late].sum()} floods")
    print("leave out one big storm at a time")
    big = table[late].groupby("storm")["flood"].sum().nlargest(5).index
    for storm in big:
        rest = table[late & (table["storm"] != storm).values]
        print(f"   without storm {storm}: {share_caught(rest, rest['past_rate'].values)[0]:.0%}")
    print("lists frozen at the start of the year, never updated in 2026")
    frozen = table[~late].groupby("sensor_id")["flood"].agg(["sum", "size"])
    average = table.loc[~late, "flood"].mean()
    score = table["sensor_id"].map((frozen["sum"] + 20 * average) / (frozen["size"] + 20)).fillna(average)
    print(f"   frozen list: {share_caught(table[late], score[late].values)[0]:.0%}")
    print("corners with little history (fewer than 50 earlier storms)")
    young = table[late & (table["past_storms"] < 50).values]
    old = table[late & (table["past_storms"] >= 50).values]
    print(f"   under 50 storms: {share_caught(young, young['past_rate'].values)[0]:.0%} of {young['flood'].sum()}, 50 or more: {share_caught(old, old['past_rate'].values)[0]:.0%} of {old['flood'].sum()}")
    found = share_caught(table[late], table.loc[late, "past_rate"].values)[1]
    random = np.random.default_rng(1)
    draws = [found.iloc[random.integers(0, len(found), len(found))] for _ in range(3000)]
    shares = [draw["caught"].sum() / draw["all"].sum() for draw in draws]
    print(f"range from redrawing storms: {np.percentile(shares, 2.5):.0%} to {np.percentile(shares, 97.5):.0%}")


def combined():
    """A plan a city could run 6 hours ahead: act on the storms with the biggest forecast, check only the worst corners."""
    from sklearn.metrics import roc_auc_score
    storms = pd.read_pickle("data/clean/early_storms.pkl")
    table = pd.read_pickle("data/clean/table_all.pkl")
    table = table[table["start"] >= "2024"]
    storms["two_hours"] = table.groupby("storm")["fc_peak_nearby"].max()
    print("which storms flood 3 or more corners (AUC, same 169 storms)")
    for name, column in (("forecast 6+ hours ahead", "six_both_peak_near"), ("newest of the two runs", "six_rain_peak_near"), ("forecast 12+ hours ahead", "six_older_peak_near"), ("forecast 2+ hours ahead", "two_hours")):
        print(f"   {name}: {roc_auc_score(storms['bad'], storms[column]):.2f}")
    random = np.random.default_rng(1)
    bad = storms["bad"].values
    draws = [pick for pick in random.integers(0, len(storms), (3000, len(storms))) if bad[pick].sum() > 1]
    scores = [roc_auc_score(bad[pick], storms["six_both_peak_near"].values[pick]) for pick in draws]
    print(f"   95% range at 6+ hours: {np.percentile(scores, 2.5):.2f} to {np.percentile(scores, 97.5):.2f}")
    print("air forecast for the first hour of rain, median storm")
    for name, column in (("water in the air, mm", "air_water_in_air_start"), ("highest storm energy, J/kg", "air_cape_max_start"), ("steering wind, m/s", "air_steer_speed_start")):
        middle = storms.groupby("bad")[column].median()
        print(f"   {name}: {middle[1]:.1f} before storms that flooded 3+ corners, {middle[0]:.1f} before the rest")
    top = table.groupby("storm")["past_rate"].rank(ascending=False, pct=True, method="first") <= 0.2
    print("act on the storms with the biggest 6-hour forecast, check 20% of corners from the list")
    for share in (0.1, 0.2, 0.3, 1.0):
        chosen = storms["six_both_peak_near"].nlargest(max(1, round(len(storms) * share))).index
        acted = table["storm"].isin(chosen)
        checks = acted & top
        floods = table["flood"].sum()
        print(f"   act on {share:.0%} of storms: {len(chosen)} storms, {table.loc[acted, 'flood'].sum() / floods:.0%} of floods in them, "
              f"{table.loc[checks, 'flood'].sum() / floods:.0%} at checked corners, 1 flood per {checks.sum() / max(table.loc[checks, 'flood'].sum(), 1):.0f} checks")


if __name__ == "__main__":
    main()
    combined()
