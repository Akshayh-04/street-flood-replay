import sys
import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from build_table import bowl_depth, count_between, find_storms, uphill_area


def test_six_dry_hours_split_storms():
    hours = pd.date_range("2024-01-01", periods=20, freq="h")
    rain = pd.DataFrame({"A": np.zeros(20)}, index=hours)
    rain.iloc[[0, 2, 12], 0] = 0.5
    assert find_storms(rain) == [(hours[0], hours[2]), (hours[12], hours[12])]


def test_bowl_holds_water_up_to_its_rim():
    land = np.full((7, 7), 5.0)
    land[3, 3] = 2.0
    depth, _ = bowl_depth(land)
    assert depth[3, 3] == 3.0
    assert depth[1, 1] == 0.0


def test_valley_collects_more_water_than_ridge():
    side = np.abs(np.arange(-20, 21))
    valley = np.tile(side, (41, 1)).astype(float) + np.arange(41)[:, None] * 0.01
    assert uphill_area(valley) > uphill_area(-valley)


def test_calls_after_the_storm_starts_are_not_counted():
    times = np.array(["2024-01-01", "2024-01-05"], dtype="datetime64[ns]")
    assert count_between(times, pd.Timestamp("2023-12-01"), pd.Timestamp("2024-01-03")) == 1


def test_flood_times_become_new_york_time():
    from build_table import to_new_york
    times = to_new_york(pd.Series(["2023-07-01T12:00:00", "2023-01-01T12:00:00"]))
    assert list(times.dt.hour) == [8, 7]
