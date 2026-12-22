"""Everything NOAA's HRRR model said at least 6 hours BEFORE each storm.

Rain for a fixed 18 hours (so the storm's real length is not leaked), the forecast made 6 hours earlier
than that one, and the state of the air: moisture, instability, wind, pressure and ground wetness.
"""
import os
import sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pyproj import Transformer
from rasterio.io import MemoryFile
from build_table import find_storms, load_rain
from get_forecast import HALF, URL, fetch

OUT = "data/raw/early/"
HOURS = 18
AIR = {"cape": ":CAPE:surface:", "cin": ":CIN:surface:", "water_in_air": ":PWAT:entire atmosphere",
       "radar_echo": ":REFC:entire atmosphere:", "temperature": ":TMP:2 m above ground:", "dew_point": ":DPT:2 m above ground:",
       "wind_east": ":UGRD:10 m above ground:", "wind_north": ":VGRD:10 m above ground:", "steer_east": ":USTM:0-6000 m",
       "steer_north": ":VSTM:0-6000 m", "spin": ":HLCY:3000-0 m", "pressure": ":MSLMA:mean sea level:",
       "ground_wetness": ":MSTAV:0 m underground:", "gust": ":GUST:surface:", "lightning": ":LTNG:entire atmosphere:",
       "mixing_height": ":HPBL:surface:"}


def crop(raw):
    with MemoryFile(raw, ext=".grib2") as memory, memory.open() as data:
        x, y = Transformer.from_crs(4326, data.crs, always_xy=True).transform(-73.97, 40.70)
        row, col = data.index(x, y)
        return data.read(1, window=((row - HALF, row + HALF), (col - HALF, col + HALF))).astype("float32")


def fields(run, lead, wanted):
    result = np.full((len(wanted), 2 * HALF, 2 * HALF), np.nan, dtype="float32")
    url = URL.format(day=run, lead=lead)
    index = fetch(url + ".idx")
    if index is None:
        return result
    lines = index.decode().splitlines()
    for spot, text in enumerate(wanted):
        for number, line in enumerate(lines):
            if text in line:
                last = int(lines[number + 1].split(":")[1]) - 1 if number + 1 < len(lines) else ""
                raw = fetch(url, {"Range": f"bytes={line.split(':')[1]}-{last}"})
                if raw is not None:
                    result[spot] = crop(raw)
                break
    return result


def storm_runs():
    used = sorted(set(pd.read_csv("data/clean/table.csv", usecols=["storm"])["storm"]))
    storms = find_storms(load_rain())
    for storm in used:
        start = storms[storm][0].tz_localize("America/New_York", ambiguous=False, nonexistent="shift_forward")
        start = start.tz_convert("UTC").tz_localize(None)
        run = (start - pd.Timedelta(hours=6)).floor("6h")
        yield storm, run, int((start - run).total_seconds() // 3600)


def main(part, backward=False):
    os.makedirs(OUT, exist_ok=True)
    every = list(storm_runs())
    starts = list(range(0, len(every), 50))
    for first in starts[::-1] if backward else starts:
        file = f"{OUT}{part}_{first:04}.npz"
        if os.path.exists(file):
            continue
        jobs, names = [], []
        for storm, run, wait in every[first:first + 50]:
            if part == "air":
                for lead in (0, wait + 1, wait + 4):
                    jobs.append((run, lead, list(AIR.values())))
                    names.append((storm, lead, wait))
                continue
            back = 6 if part == "older" else 0
            for hour in range(1, HOURS + 1):
                lead = wait + hour + back
                jobs.append((run - pd.Timedelta(hours=back), lead, [f":APCP:surface:{lead - 1}-{lead} hour acc"]))
                names.append((storm, hour, wait))
        found = np.stack(Parallel(n_jobs=8, prefer="threads")(delayed(fields)(*job) for job in jobs))
        np.savez_compressed(file, names=np.array(names), values=found)
        print(part, first + 50, "missing", round(float(np.isnan(found[:, :, 0, 0]).mean()), 3), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], backward="backward" in sys.argv)  # a second copy can work from the other end
