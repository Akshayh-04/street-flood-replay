"""Build one row per sensor per storm: rain, land shape, drains, complaints, and did it flood."""
import glob
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio.features
import rasterio.transform
from pyproj import Transformer
from scipy.spatial import cKDTree
from skimage.io import imread
from skimage.morphology import reconstruction

RAW = "data/raw/"
CELL = 10
LEFT, BOTTOM, CELLS = 560000, 4480000, 5000
TOP = BOTTOM + CELLS * CELL
STATIONS = {"NYC": (40.779, -73.969), "JFK": (40.639, -73.762),
            "LGA": (40.779, -73.880), "EWR": (40.683, -74.169)}
TO_METERS = Transformer.from_crs(4326, 26918, always_xy=True)


def add_xy(table):
    table["x"], table["y"] = TO_METERS.transform(table["longitude"].values, table["latitude"].values)
    return table


# ---------- rain and storms ----------
def load_rain():
    parts = [pd.read_csv(path) for path in sorted(glob.glob(RAW + "rain_*.csv"))]
    rain = pd.concat(parts).drop_duplicates()
    rain["valid"] = pd.to_datetime(rain["valid"])
    # Stations report the running total for the hour ending near minute 51.
    rain["hour"] = (rain["valid"] + pd.Timedelta(minutes=8)).dt.floor("h")
    hourly = rain.groupby(["hour", "station"])["p01i"].max().unstack().fillna(0)
    every_hour = pd.date_range(hourly.index.min(), hourly.index.max(), freq="h")
    return hourly.reindex(every_hour, fill_value=0)


def find_storms(hourly):
    """A storm is rain anywhere, ended by 6 dry hours."""
    wet = hourly.index[hourly.max(axis=1) >= 0.01]
    storms = []
    start = wet[0]
    last = wet[0]
    for hour in wet[1:]:
        if hour - last > pd.Timedelta(hours=6):
            storms.append((start, last))
            start = hour
        last = hour
    storms.append((start, last))
    return storms


def sensor_rain_weights(sensors):
    """Closer rain gauges count more."""
    weights = {}
    for row in sensors.itertuples():
        values = []
        for name in ["EWR", "JFK", "LGA", "NYC"]:
            lat, lon = STATIONS[name]
            x, y = TO_METERS.transform(lon, lat)
            distance = np.hypot(row.x - x, row.y - y)
            values.append(1 / distance ** 2)
        weights[row.sensor_id] = np.array(values) / sum(values)
    return weights


# ---------- measured floods ----------
def to_new_york(times):
    """The flood file is in GMT. Rain and 311 calls are in New York time."""
    return pd.to_datetime(times).dt.tz_localize("UTC").dt.tz_convert("America/New_York").dt.tz_localize(None)


def load_events():
    events = pd.read_csv(RAW + "flood_events.csv")
    for name in ("flood_start_time", "flood_end_time"):
        events[name] = to_new_york(events[name])
    return events


# ---------- land shape ----------
def load_elevation():
    grid = np.full((CELLS, CELLS), np.nan)
    for x in (560000, 585000):
        for y in (4480000, 4505000):
            piece = imread(f"{RAW}elev_{x}_{y}.tif").astype(float)
            piece[(piece < -50) | (piece > 500)] = np.nan
            row = (TOP - (y + 25000)) // CELL
            col = (x - LEFT) // CELL
            grid[row:row + 2500, col:col + 2500] = piece
    return np.where(np.isnan(grid), 0, grid)


def bowl_depth(grid):
    """How deep water would sit before it could spill out, if drains did nothing."""
    seed = np.full_like(grid, grid.max())
    seed[0, :], seed[-1, :], seed[:, 0], seed[:, -1] = grid[0, :], grid[-1, :], grid[:, 0], grid[:, -1]
    filled = reconstruction(seed, grid, method="erosion")
    return filled - grid, filled


def uphill_area(window):
    """Count the cells whose water runs through the center cell."""
    size = window.shape[0]
    flow = np.ones(size * size)
    padded = np.pad(window, 1, constant_values=np.inf)
    drops = []
    steps = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    for down, right in steps:
        neighbor = padded[1 + down:1 + down + size, 1 + right:1 + right + size]
        drops.append((window - neighbor) / np.hypot(down, right))
    drops = np.array(drops)
    best = drops.argmax(axis=0).ravel()
    lower = drops.max(axis=0).ravel() > 0
    offsets = np.array([down * size + right for down, right in steps])
    for cell in np.argsort(-window.ravel()):
        if lower[cell]:
            flow[cell + offsets[best[cell]]] += flow[cell]
    center = size // 2
    near = flow.reshape(size, size)[center - 2:center + 3, center - 2:center + 3]
    return near.max() * CELL * CELL / 10000


def add_land(sensors, grid):
    depth, filled = bowl_depth(grid)
    rows_y, cols_x = np.ogrid[-100:101, -100:101]
    distance = np.hypot(rows_y, cols_x) * CELL
    results = []
    for row in sensors.itertuples():
        r = int((TOP - row.y) // CELL)
        c = int((row.x - LEFT) // CELL)
        window = grid[r - 100:r + 101, c - 100:c + 101]
        here = grid[r - 1:r + 2, c - 1:c + 2].min()
        item = {"sensor_id": row.sensor_id, "elevation_m": here,
                "bowl_depth_m": depth[r - 2:r + 3, c - 2:c + 3].max(),
                "slope": np.hypot(*np.gradient(grid[r - 5:r + 6, c - 5:c + 6], CELL)).mean(),
                "uphill_hectares": uphill_area(filled[r - 100:r + 101, c - 100:c + 101]
                                               + depth[r - 100:r + 101, c - 100:c + 101] * -1e-6)}
        for radius in (100, 250, 1000):
            item[f"below_{radius}m"] = window[distance <= radius].mean() - here
        results.append(item)
    return sensors.merge(pd.DataFrame(results), on="sensor_id")


def add_city_map(sensors, names):
    transform = rasterio.transform.from_origin(LEFT, TOP, CELL, CELL)
    yy, xx = np.ogrid[-10:11, -10:11]
    distance = np.hypot(yy, xx) * CELL
    for name, pattern in names.items():
        path = glob.glob(f"data/clean/map/*/*/*{pattern}*.gdb")[0]
        shapes = gpd.read_file(path).to_crs(26918)
        shapes = shapes[shapes["Flooding_Category"].isin([1, 2])]
        grid = rasterio.features.rasterize(((s, 1) for s in shapes.geometry), out_shape=(CELLS, CELLS),
                                           transform=transform, all_touched=True, dtype="uint8")
        on_map, share = [], []
        for row in sensors.itertuples():
            r = int((TOP - row.y) // CELL)
            c = int((row.x - LEFT) // CELL)
            window = grid[r - 10:r + 11, c - 10:c + 11]
            on_map.append(int(window[distance <= 20].max()))
            share.append(window[distance <= 100].mean())
        sensors[f"{name}_within_20m"] = on_map
        sensors[f"{name}_share_100m"] = share
    return sensors


def add_drains(sensors):
    drains = add_xy(pd.read_csv(RAW + "catch_basins.csv").dropna(subset=["latitude", "longitude"]))
    tree = cKDTree(drains[["x", "y"]])
    points = sensors[["x", "y"]].values
    sensors["nearest_drain_m"] = tree.query(points)[0]
    for radius in (50, 100, 250):
        sensors[f"drains_{radius}m"] = [len(found) for found in tree.query_ball_point(points, radius)]
    return sensors


# ---------- complaints ----------
def load_complaints():
    parts = [pd.read_csv(path) for path in sorted(glob.glob(RAW + "complaints_*.csv"))]
    table = pd.concat(parts).dropna(subset=["latitude", "longitude"]).drop_duplicates("unique_key")
    table["time"] = pd.to_datetime(table["created_date"])
    kinds = {"Street Flooding (SJ)": "flood", "Flooding on Street": "flood", "Highway Flooding (SH)": "flood",
             "Flooding on Highway": "flood", "Catch Basin Clogged/Flooding (Use Comments) (SC)": "clog",
             "Catch Basin Clogged": "clog", "Sewer Backup (Use Comments) (SA)": "backup"}
    table["kind"] = table["descriptor"].map(kinds)
    return add_xy(table)


def nearby_times(sensors, complaints, kind, radius):
    some = complaints[complaints["kind"] == kind].sort_values("time")
    tree = cKDTree(some[["x", "y"]])
    times = some["time"].values
    found = tree.query_ball_point(sensors[["x", "y"]].values, radius)
    return {sensor: np.sort(times[index]) for sensor, index in zip(sensors["sensor_id"], found)}


def count_between(times, start, end):
    return int(np.searchsorted(times, np.datetime64(end)) - np.searchsorted(times, np.datetime64(start)))


def main():
    sensors = add_xy(pd.read_csv(RAW + "sensors.csv"))
    sensors["date_installed"] = pd.to_datetime(sensors["date_installed"])
    sensors["date_removed"] = pd.to_datetime(sensors["date_removed"])
    sensors = add_land(sensors, load_elevation())
    sensors = add_city_map(sensors, {"map_moderate": "2_13*Current", "map_extreme": "3_66"})
    sensors = add_drains(sensors)
    sensors.to_csv("data/clean/sensors.csv", index=False)

    hourly = load_rain()
    storms = find_storms(hourly)
    weights = sensor_rain_weights(sensors)
    events = load_events()
    complaints = load_complaints()
    near = {}
    for kind in ("flood", "clog", "backup"):
        near[kind] = nearby_times(sensors, complaints, kind, 250)
    last_event = events["flood_start_time"].max()

    events_by_sensor = {name: group for name, group in events.groupby("sensor_id")}
    hours = hourly.index
    rows = []
    for number, (start, end) in enumerate(storms):
        if end > last_event or start < pd.Timestamp("2021-01-05"):
            continue
        first, last = hours.get_loc(start), hours.get_loc(end)
        block = hourly.values[first:last + 1]
        before = hourly.values[max(0, first - 72):first]
        if block.sum(axis=0).max() < 0.2:
            continue
        for sensor in sensors.itertuples():
            if sensor.date_installed + pd.Timedelta(days=1) > start:
                continue
            if pd.notna(sensor.date_removed) and sensor.date_removed < end + pd.Timedelta(hours=6):
                continue
            rain = block @ weights[sensor.sensor_id]
            if rain.sum() < 0.2:
                continue
            row = {"sensor_id": sensor.sensor_id, "storm": number, "start": start,
                   "rain_total": rain.sum(), "rain_peak_1h": rain.max(),
                   "rain_peak_3h": pd.Series(rain).rolling(3, min_periods=1).sum().max(),
                   "storm_hours": len(rain), "rain_before_72h": (before @ weights[sensor.sensor_id]).sum()}
            # Only complaints made BEFORE the storm, so the model can't peek.
            for kind in ("flood", "clog", "backup"):
                times = near[kind][sensor.sensor_id]
                row[f"{kind}_calls_year"] = count_between(times, start - pd.Timedelta(days=365), start)
            row["clog_calls_30d"] = count_between(near["clog"][sensor.sensor_id],
                                                  start - pd.Timedelta(days=30), start)
            row["called_311"] = count_between(near["flood"][sensor.sensor_id], start, end + pd.Timedelta(hours=24))
            row["max_depth"] = 0.0
            if sensor.sensor_id in events_by_sensor:
                group = events_by_sensor[sensor.sensor_id]
                hit = group[(group["flood_start_time"] >= start - pd.Timedelta(hours=1))
                            & (group["flood_start_time"] <= end + pd.Timedelta(hours=6))]
                if len(hit) > 0:
                    row["max_depth"] = hit["max_depth_inches"].max()
            rows.append(row)
    table = pd.DataFrame(rows)
    keep = [c for c in sensors.columns if c not in ("location", "date_installed", "date_removed")]
    table = table.merge(sensors[keep], on="sensor_id")
    table.to_csv("data/clean/table.csv", index=False)
    print(len(table), "rows,", table["storm"].nunique(), "storms,", table["sensor_id"].nunique(), "sensors")
    print(table.groupby("tidally_influenced")["max_depth"].agg(rows="size", any_flood=lambda d: (d > 0).sum(),
          four_inches=lambda d: (d >= 4).sum()))
    inland = table[table["tidally_influenced"] == "No"]
    print(inland.groupby(inland["start"].dt.year)["max_depth"].agg(
          rows="size", any_flood=lambda d: (d > 0).mean().round(4), four=lambda d: (d >= 4).mean().round(4)))
    inland_ids = set(sensors[sensors["tidally_influenced"] == "No"]["sensor_id"])
    print("inland flood events in raw data:", events["sensor_id"].isin(inland_ids).sum())



if __name__ == "__main__":
    main()
