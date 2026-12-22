"""Build San Francisco tables: one row per day (rain, calls) and one row per 100 m square."""
import glob
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio.features
import rasterio.transform
from pyproj import Transformer
from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter
from scipy.spatial import cKDTree
from skimage.io import imread
from build_table import bowl_depth

RAW = "data/raw/sf/"
LEFT, TOP, SIZE, CELL, SQUARE = 542000, 4186000, 1400, 10, 100
TO_METERS = Transformer.from_crs(4326, 26910, always_xy=True)
LEAF_DROPPERS = ("Platanus", "Ginkgo", "Prunus", "Pyrus", "Ulmus", "Acer", "Liquidambar", "Fraxinus", "Quercus palustris")


def to_meters(table, lon, lat):
    table["x"], table["y"] = TO_METERS.transform(table[lon].values, table[lat].values)
    return table


def load_calls():
    calls = pd.read_csv(RAW + "calls.csv", parse_dates=["requested_datetime"])
    calls = calls[calls["lat"].between(37.7, 37.84)]
    calls = calls[calls["service_details"].str.contains("street", case=False, na=False)]
    calls = calls[~calls["status_notes"].str.contains("invalid", case=False, na=False)]
    calls["day"] = calls["requested_datetime"].dt.normalize()
    return to_meters(calls, "long", "lat")


def load_days():
    rain = pd.concat(pd.read_csv(path) for path in sorted(glob.glob(RAW + "rain_*.csv"))).drop_duplicates()
    rain["hour"] = (pd.to_datetime(rain["valid"]) + pd.Timedelta(minutes=5)).dt.floor("h")
    hourly = rain.groupby(["station", "hour"])["p01i"].max().unstack(0).mean(axis=1)
    days = pd.DataFrame({"rain": hourly.resample("D").sum(), "peak_hour": hourly.resample("D").max()})
    days["winter"] = days.index.year + (days.index.month >= 7)
    days["rain_yesterday"] = days["rain"].shift(1).fillna(0)
    days["season_rain_before"] = days.groupby("winter")["rain"].cumsum() - days["rain"]
    return days.loc["2008-07-01":"2026-12-20"]


def water_flow(ground):
    """Send each 10 m cell's water to its lowest neighbor and count the hectares that arrive."""
    size = ground.shape[0]
    flat = ground.ravel()
    flow = np.ones(size * size)
    steps = [-size - 1, -size, -size + 1, -1, 1, size - 1, size, size + 1]
    for cell in np.argsort(-flat):
        row, col = divmod(cell, size)
        if row in (0, size - 1) or col in (0, size - 1):
            continue
        lowest = min(steps, key=lambda step: flat[cell + step])
        if flat[cell + lowest] < flat[cell]:
            flow[cell + lowest] += flow[cell]
    return flow.reshape(size, size) * CELL * CELL / 10000


def by_square(grid, how):
    blocks = grid.reshape(SIZE // 10, 10, SIZE // 10, 10)
    return getattr(blocks, how)(axis=(1, 3)).ravel()


def count_near(squares, points, radius):
    found = cKDTree(points[["x", "y"]]).query_ball_point(squares[["x", "y"]].values, radius)
    return np.array([len(item) for item in found])


def main():
    calls, days = load_calls(), load_days()
    days["calls"] = calls.groupby("day").size().reindex(days.index, fill_value=0)

    picture = imread(RAW + "elevation.tif").astype(float)
    picture[(picture < -50) | (picture > 500)] = 0
    ground = picture.reshape(SIZE, 2, SIZE, 2).mean(axis=(1, 3))
    depth, filled = bowl_depth(ground)
    flow = water_flow(filled - depth * 1e-6)

    number = np.arange((SIZE // 10) ** 2)
    squares = pd.DataFrame({"square": number, "x": LEFT + number % 140 * SQUARE + 50,
                            "y": TOP - number // 140 * SQUARE - 50})
    squares["elevation"] = by_square(ground, "mean")
    squares["below_250m"] = by_square(uniform_filter(ground, 51) - ground, "max")
    squares["bowl_depth"] = by_square(depth, "max")
    squares["uphill_hectares"] = by_square(flow, "max")
    squares["steepness"] = by_square((maximum_filter(ground, 3) - minimum_filter(ground, 3)) / 20, "mean")

    zone = gpd.read_file(RAW + "flood_zone.geojson").to_crs(26910)
    shape = rasterio.transform.from_origin(LEFT, TOP, CELL, CELL)
    marked = rasterio.features.rasterize(zone.geometry, out_shape=(SIZE, SIZE), transform=shape, all_touched=True)
    squares["city_flood_zone"] = by_square(marked, "max")

    drains = pd.read_csv(RAW + "drains.csv").dropna(subset=["location"])
    spot = drains["location"].str.extract(r"\(\s*(-?[\d.]+)[,\s]+(-?[\d.]+)").astype(float)
    drains["lon"], drains["lat"] = spot[0], spot[1]
    drains = to_meters(drains.dropna(subset=["lon"]), "lon", "lat")
    trees = to_meters(pd.read_csv(RAW + "trees.csv").query("37.7 < latitude < 37.84"), "longitude", "latitude")
    habit = to_meters(pd.read_csv(RAW + "cleaning_calls.csv").query("37.7 < lat < 37.84"), "long", "lat")
    droppers = trees[trees["species"].fillna("").str.startswith(LEAF_DROPPERS)]
    squares["drains"] = count_near(squares, drains, 100)
    squares["trees"] = count_near(squares, trees, 100)
    squares["leaf_drop_trees"] = count_near(squares, droppers, 100)
    squares["leaf_drop_share"] = squares["leaf_drop_trees"] / squares["trees"].clip(lower=1)
    near = cKDTree(habit[["x", "y"]]).query_ball_point(squares[["x", "y"]].values, 100)
    weight = habit["n"].values
    squares["other_311_calls"] = [weight[item].sum() for item in near]

    sweeping = gpd.read_file(RAW + "sweeping.geojson").to_crs(26910)
    sweeping = sweeping[sweeping.geometry.notna()]
    weeks = ["week1", "week2", "week3", "week4", "week5"]
    sweeping["passes"] = sweeping[weeks].astype(int).sum(axis=1)
    street = sweeping.groupby("cnn").agg(passes=("passes", "sum"), geometry=("geometry", "first"))
    street = gpd.GeoDataFrame(street, crs=26910)
    middle = gpd.GeoDataFrame(squares[["square"]], geometry=gpd.points_from_xy(squares.x, squares.y), crs=26910)
    joined = gpd.sjoin(middle.assign(geometry=middle.buffer(70)), street, how="left")
    squares["sweeps_a_month"] = joined.groupby("square")["passes"].mean().fillna(0).values

    def to_square(table):
        return ((TOP - table["y"]) // SQUARE * 140 + (table["x"] - LEFT) // SQUARE).astype(int)

    calls["square"] = to_square(calls)
    calls = calls.join(days[["rain", "rain_yesterday", "winter"]], on="day").dropna(subset=["rain"])
    calls["rainy"] = (calls["rain"] >= 0.25) | (calls["rain_yesterday"] >= 0.5)
    calls["dry"] = (calls["rain"] < 0.01) & (calls["rain_yesterday"] < 0.01)
    squares = squares[(squares["drains"] > 0) & (squares["other_311_calls"] > 0)]
    calls[["day", "square", "rainy", "dry", "winter", "rain", "x", "y"]].to_csv("data/clean/sf_calls.csv", index=False)
    days.to_csv("data/clean/sf_days.csv", index_label="day")
    squares.to_csv("data/clean/sf_squares.csv", index=False)
    print(len(calls), "street flood calls:", calls.rainy.sum(), "rainy,", calls.dry.sum(), "dry")
    print(len(drains), "drains", len(trees), "trees", len(droppers), "leaf droppers")
    print("calls inside kept squares:", round(calls.square.isin(squares.square).mean(), 3))
    print(squares.describe().T[["count", "mean", "50%", "max"]].round(2))


if __name__ == "__main__":
    main()
