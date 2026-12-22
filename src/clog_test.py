"""Do drains that were REALLY blocked when the storm hit flood more?

Compares calls where the crew found a blockage with calls where the crew found nothing.
If only the real blockages matter, the effect is about clogs and not about who calls 311.
"""
import os
import warnings
import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree
from statsmodels.discrete.conditional_models import ConditionalLogit
from build_table import add_xy

warnings.filterwarnings("ignore")
FILE = "data/raw/clog_calls_with_results.csv"


def download():
    if os.path.exists(FILE):
        return
    params = {"$select": "unique_key,created_date,closed_date,resolution_action_updated_date,"
                         "resolution_description,latitude,longitude",
              "$where": "agency='DEP' and descriptor in('Catch Basin Clogged/Flooding (Use Comments) (SC)',"
                        "'Catch Basin Clogged')", "$limit": 100000}
    response = requests.get("https://data.cityofnewyork.us/resource/erm2-nwe9.csv", params=params, timeout=170)
    response.raise_for_status()
    with open(FILE, "w") as file:
        file.write(response.text)


def load_calls():
    calls = add_xy(pd.read_csv(FILE).dropna(subset=["latitude", "longitude"]))
    text = calls["resolution_description"].fillna("")
    real = text.str.contains("cleaned the catch basin|debris was obstructing")
    nothing = text.str.contains("could not find the problem")
    calls["result"] = np.select([real, nothing], ["blocked", "nothing found"], "other")
    calls["opened"] = pd.to_datetime(calls["created_date"])
    calls["closed"] = pd.to_datetime(calls["closed_date"])
    return calls


def add_counts(table, calls, result, radius):
    """Open = called before the storm, crew came after it began. Fixed = crew cleaned it in the 90 days before."""
    some = calls[(calls["result"] == result) & calls["closed"].notna()]
    places = table.groupby("sensor_id")[["x", "y"]].first()
    found = cKDTree(some[["x", "y"]]).query_ball_point(places.values, radius)
    opened, closed = some["opened"].values, some["closed"].values
    near = dict(zip(places.index, found))
    still_open, fixed, year = [], [], []
    for sensor, start in zip(table["sensor_id"], table["start"].values):
        a, b = opened[near[sensor]], closed[near[sensor]]
        still_open.append(((a < start) & (a > start - np.timedelta64(60, "D")) & (b > start)).sum())
        fixed.append(((b < start) & (b > start - np.timedelta64(90, "D"))).sum())
        year.append(((a < start) & (a > start - np.timedelta64(365, "D"))).sum())
    return np.array(still_open), np.array(fixed), np.array(year)


def odds(table, columns, groups):
    fit = ConditionalLogit(table["flood"], table[columns], groups=table[groups]).fit(disp=0)
    ranges = np.exp(np.asarray(fit.conf_int()))
    for name, value, (low, high) in zip(columns, np.exp(np.asarray(fit.params)), ranges):
        if not name.startswith("rain"):
            print(f"    {name}: odds x{value:.2f} ({low:.2f} to {high:.2f})")


def main():
    download()
    calls = load_calls()
    print(calls["result"].value_counts().to_string())
    print("median days until the crew closes a real blockage:",
          round((calls.closed - calls.opened)[calls.result == "blocked"].dt.total_seconds().median() / 86400, 1))
    real = calls[calls.result == "blocked"]
    print("real blockages by month called:", (real.opened.dt.month.value_counts(normalize=True).sort_index() * 100).round().astype(int).to_dict())

    table = pd.read_csv("data/clean/table_radar.csv", parse_dates=["start"])
    table["rain_burst"] = np.log(table["radar_peak_15m"] + 0.02)
    table["rain_hour"] = np.log(table["radar_peak_1h"] + 0.02)
    table["rain_all"] = np.log(table["radar_total"] + 0.05)
    rain = ["rain_burst", "rain_hour", "rain_all"]
    for radius in (100, 250):
        for result, short in (("blocked", "blocked"), ("nothing found", "false_alarm")):
            still_open, fixed, year = add_counts(table, calls, result, radius)
            table[f"{short}_during"] = (still_open > 0).astype(int)
            table[f"{short}_visited_90d"] = (fixed > 0).astype(int)
            table[f"{short}_past_year"] = np.log1p(year)
        print(f"\nWITHIN {radius} m")
        for name in ("blocked_during", "false_alarm_during"):
            part = table[table[name] == 1]
            print(f"  {name}: {len(part)} corner-storms, {part.flood.sum()} floods")
        print("  Same corner, different storms, same rain:")
        odds(table, rain + ["blocked_during", "false_alarm_during", "blocked_visited_90d", "false_alarm_visited_90d"], "sensor_id")
        print("  Same storm, different corners, same rain (chronic clog spots):")
        odds(table, rain + ["blocked_past_year", "false_alarm_past_year"], "storm")


if __name__ == "__main__":
    main()
