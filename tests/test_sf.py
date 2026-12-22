import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from sf_build import water_flow
from sf_test import storm_days


def test_many_calls_on_one_day_count_once():
    calls = pd.DataFrame({"square": [1, 1, 1, 2], "rainy": [True, True, True, False],
                          "day": pd.to_datetime(["2023-01-04", "2023-01-04", "2023-01-09", "2023-01-04"])})
    squares = pd.DataFrame({"square": [1, 2, 3]})
    assert list(storm_days(calls, squares, "rainy")) == [2, 0, 0]
    assert list(storm_days(calls, squares, "rainy", before=pd.Timestamp("2023-01-05"))) == [1, 0, 0]


def test_water_collects_downhill():
    ground = np.tile(np.arange(7, 0, -1.0), (7, 1))
    flow = water_flow(ground)
    assert flow[3, 5] > flow[3, 2]
