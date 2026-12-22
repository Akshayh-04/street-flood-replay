"""What did NOAA's HRRR model forecast at least 2 hours BEFORE each storm? Saves inches per hour over New York."""
import os
import re
import time
import numpy as np
import pandas as pd
import requests
from joblib import Parallel, delayed
from pyproj import Transformer
from rasterio.io import MemoryFile
from build_table import find_storms, load_rain

URL = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{day:%Y%m%d}/conus/hrrr.t{day:%H}z.wrfsfcf{lead:02}.grib2"
OUT = "data/raw/forecast/"
HALF = 14  # a 28 x 28 square of 3 km cells around the city


def fetch(url, headers=None):
    for attempt in range(4):
        try:
            reply = requests.get(url, headers=headers, timeout=40)
            if reply.status_code == 404:
                return None
            reply.raise_for_status()
            return reply.content
        except requests.RequestException:
            time.sleep(2 * (attempt + 1))
    return None


def one_hour(run, lead):
    """Rain forecast for the hour ending `lead` hours after the forecast was made."""
    blank = np.full((2 * HALF, 2 * HALF), np.nan, dtype="float32")
    url = URL.format(day=run, lead=lead)
    index = fetch(url + ".idx")
    if index is None:
        return blank
    lines = index.decode().splitlines()
    for number, line in enumerate(lines):
        if re.search(rf"APCP:surface:{lead - 1}-{lead} hour acc", line):
            first = int(line.split(":")[1])
            last = int(lines[number + 1].split(":")[1]) - 1 if number + 1 < len(lines) else ""
            raw = fetch(url, {"Range": f"bytes={first}-{last}"})
            if raw is None:
                return blank
            with MemoryFile(raw, ext=".grib2") as memory, memory.open() as data:
                x, y = Transformer.from_crs(4326, data.crs, always_xy=True).transform(-73.97, 40.70)
                row, col = data.index(x, y)
                window = ((row - HALF, row + HALF), (col - HALF, col + HALF))
                return data.read(1, window=window).astype("float32") / 25.4
    return blank


def main():
    os.makedirs(OUT, exist_ok=True)
    used = sorted(set(pd.read_csv("data/clean/table.csv", usecols=["storm"])["storm"]))
    storms = find_storms(load_rain())
    for first in range(0, len(used), 40):
        file = f"{OUT}{first:04}.npz"
        if os.path.exists(file):
            continue
        jobs, names = [], []
        for storm in used[first:first + 40]:
            start, end = storms[storm]
            start = start.tz_localize("America/New_York", ambiguous=False, nonexistent="shift_forward")
            start = start.tz_convert("UTC").tz_localize(None)
            hours = min(int((end - storms[storm][0]).total_seconds() // 3600) + 1, 24)
            run = (start - pd.Timedelta(hours=2)).floor("6h")
            wait = int((start - run).total_seconds() // 3600)
            for hour in range(1, hours + 1):
                jobs.append((run, wait + hour))
                names.append((storm, hour, wait))
        squares = Parallel(n_jobs=12, prefer="threads")(delayed(one_hour)(*job) for job in jobs)
        np.savez_compressed(file, names=np.array(names), rain=np.stack(squares))
        print(first + 40, "storms", len(jobs), "hours, missing", int(np.isnan(np.stack(squares)[:, 0, 0]).sum()), flush=True)


if __name__ == "__main__":
    main()
