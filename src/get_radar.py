"""Download NOAA radar rain for storm hours and keep only the New York square (about 1 km cells)."""
import gzip
import os
import time
import numpy as np
import pandas as pd
import requests
import rasterio
from joblib import Parallel, delayed
from rasterio.io import MemoryFile
from build_table import find_storms, load_rain

ARCHIVE = "https://noaa-mrms-pds.s3.amazonaws.com/CONUS/"
HOURLY = "MultiSensor_QPE_01H_Pass2_00.00"
QUARTER = "RadarOnly_QPE_15M_00.00"
WEST, SOUTH, EAST, NORTH = -74.30, 40.45, -73.65, 40.95
SHAPE = (50, 65)


def get_square(product, when):
    """Rain in inches for one time stamp (UTC). Returns blanks if NOAA has no file."""
    name = f"MRMS_{product}_{when:%Y%m%d-%H%M%S}.grib2.gz"
    url = f"{ARCHIVE}{product}/{when:%Y%m%d}/{name}"
    for attempt in range(4):
        try:
            response = requests.get(url, timeout=40)
            if response.status_code == 404:
                return np.full(SHAPE, np.nan, dtype="float32")
            response.raise_for_status()
            raw = gzip.decompress(response.content)
            with MemoryFile(raw, ext=".grib2") as memory, memory.open() as data:
                window = rasterio.windows.from_bounds(WEST, SOUTH, EAST, NORTH, data.transform)
                square = data.read(1, window=window.round_offsets().round_lengths()).astype("float32")
            square[square < 0] = np.nan
            return square / 25.4
        except (requests.RequestException, OSError):
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("Could not get " + url)


def storm_hours():
    """Gauge hour 13 covers 12:51 to 13:51, so it matches the radar total ending at 14:00."""
    hourly = load_rain()
    used = set(pd.read_csv("data/clean/table.csv", usecols=["storm"])["storm"])
    hours = []
    for number, (start, end) in enumerate(find_storms(hourly)):
        if number in used:
            hours.extend(pd.date_range(start, end, freq="h"))
    hours = pd.DatetimeIndex(hours)
    ends = (hours + pd.Timedelta(hours=1)).tz_localize("America/New_York", ambiguous=False,
                                                       nonexistent="shift_forward")
    return hours, ends.tz_convert("UTC").tz_localize(None)


def collect(product, times, path):
    """Save in chunks so a stopped download can carry on."""
    os.makedirs(path, exist_ok=True)
    for first in range(0, len(times), 400):
        file = f"{path}/{first:06}.npy"
        if os.path.exists(file):
            continue
        squares = Parallel(n_jobs=10)(delayed(get_square)(product, when) for when in times[first:first + 400])
        np.save(file, np.stack(squares))
        print(product, first + len(squares), "of", len(times), flush=True)
    return np.concatenate([np.load(f"{path}/{first:06}.npy") for first in range(0, len(times), 400)])


def main():
    hours, ends = storm_hours()
    hourly = collect(HOURLY, ends, "data/raw/radar_hourly")
    # Only hours with 0.2+ inches somewhere in the city need the finer data.
    heavy = np.nan_to_num(np.nanmax(hourly.reshape(len(hourly), -1), axis=1)) >= 0.2
    quarter_times = []
    for end in ends[heavy]:
        for minutes in (45, 30, 15, 0):
            quarter_times.append(end - pd.Timedelta(minutes=minutes))
    print("hours", len(hours), "heavy hours", heavy.sum(), flush=True)
    quarters = collect(QUARTER, quarter_times, "data/raw/radar_quarter")
    peak = quarters.reshape(heavy.sum(), 4, *SHAPE)
    peak = np.nanmax(peak, axis=1)
    quarter_peak = hourly / 4  # light hours: assume steady rain
    quarter_peak[heavy] = np.where(np.isnan(peak), quarter_peak[heavy], peak)
    np.savez_compressed("data/clean/radar.npz", hours=hours.values, hourly=hourly, quarter_peak=quarter_peak)
    print("missing cells:", round(float(np.isnan(hourly).mean()), 4), "missing quarter files:",
          int(np.isnan(quarters).all(axis=(1, 2)).sum()), "of", len(quarters))


if __name__ == "__main__":
    main()
