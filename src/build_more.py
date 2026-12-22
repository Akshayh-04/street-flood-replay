"""Add two things to the table: the rain that was FORECAST before each storm, and indirect clues about each corner."""
import glob
import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from build_table import TO_METERS

RAW = "data/raw/indirect/"
LEAF_DROPPERS = ("Platanus", "Acer", "Quercus", "Ginkgo", "Tilia", "Pyrus", "Gleditsia", "Prunus", "Ulmus")
HALF = 14


def points(table, lon="longitude", lat="latitude"):
    table = table.dropna(subset=[lon, lat]).copy()
    table["x"], table["y"] = TO_METERS.transform(table[lon].values, table[lat].values)
    return table


def near_mean(sensors, table, radius, column=None):
    """Average of a column within a radius, or a count when no column is given."""
    found = cKDTree(table[["x", "y"]]).query_ball_point(sensors[["x", "y"]].values, radius)
    if column is None:
        return np.array([len(item) for item in found], dtype=float)
    values = table[column].values
    return np.array([np.nanmean(values[item]) if len(item) else np.nan for item in found])


def corner_clues():
    sensors = pd.read_csv("data/clean/sensors.csv")[["sensor_id", "x", "y"]]
    lots = points(pd.read_csv(RAW + "lots.csv"))
    built = lots[lots["yearbuilt"].between(1800, 2026)]
    sensors["building_year"] = near_mean(sensors, built, 250, "yearbuilt")  # stands in for pipe age
    area = lots[(lots["lotarea"] > 0) & (lots["lotarea"] < 1e6)].copy()
    area["density"] = (area["bldgarea"] / area["lotarea"]).clip(upper=20)
    sensors["building_density"] = near_mean(sensors, area, 250, "density")  # stands in for paved ground
    area["open"] = (area["landuse"] == 9).astype(float)
    sensors["open_space"] = near_mean(sensors, area, 250, "open")
    area["industrial"] = (area["landuse"] == 6).astype(float)
    sensors["industrial"] = near_mean(sensors, area, 250, "industrial")
    trees = points(pd.read_csv(RAW + "trees.csv"))
    sensors["trees"] = near_mean(sensors, trees, 100)
    sensors["leaf_drop_trees"] = near_mean(sensors, trees[trees["spc_latin"].fillna("").str.startswith(LEAF_DROPPERS)], 100)
    litter = points(pd.read_csv(RAW + "litter.csv"), "lon", "lat")
    found = cKDTree(litter[["x", "y"]]).query_ball_point(sensors[["x", "y"]].values, 300)
    sensors["litter_calls"] = [litter["n"].values[item].sum() for item in found]
    breaks = points(pd.read_csv(RAW + "breaks.csv", parse_dates=["created_date"]))
    sensors["cave_ins"] = near_mean(sensors, breaks[breaks["created_date"] < "2021-01-01"], 500)  # stands in for bad pipes
    green = pd.read_csv(RAW + "green.csv", low_memory=False)
    spot = green["the_geom"].str.extract(r"\((-?[\d.]+) ([\d.]+)\)").astype(float)
    green["longitude"], green["latitude"] = spot[0], spot[1]
    sensors["rain_gardens"] = near_mean(sensors, points(green), 250)

    places = gpd.GeoDataFrame(sensors[["sensor_id"]], geometry=gpd.points_from_xy(sensors.x, sensors.y), crs=26918)
    streets = gpd.read_file(RAW + "streets.geojson").to_crs(26918)
    streets["streetwidth"] = pd.to_numeric(streets["streetwidth"], errors="coerce")
    streets["highway"] = pd.to_numeric(streets["rw_type"], errors="coerce").isin([2, 3, 9]).astype(float)
    hit = gpd.sjoin_nearest(places, streets[streets["streetwidth"] > 0][["streetwidth", "geometry"]], max_distance=80)
    sensors["street_width"] = sensors["sensor_id"].map(hit.groupby("sensor_id")["streetwidth"].max())
    around = gpd.sjoin(places.assign(geometry=places.buffer(150)), streets[["highway", "geometry"]])
    sensors["near_highway"] = sensors["sensor_id"].map(around.groupby("sensor_id")["highway"].max())
    paving = gpd.read_file(RAW + "paving.geojson", columns=["systemrating"]).to_crs(26918)
    paving["systemrating"] = pd.to_numeric(paving["systemrating"], errors="coerce")
    around = gpd.sjoin(places.assign(geometry=places.buffer(100)), paving.dropna()[["systemrating", "geometry"]])
    sensors["paving_rating"] = sensors["sensor_id"].map(around.groupby("sensor_id")["systemrating"].mean())
    return sensors.drop(columns=["x", "y"])


def forecast(table):
    """Forecast grid cells are 3 km. Row 14, column 14 is the cell at (-73.97, 40.70)."""
    names, rain = [], []
    for path in sorted(glob.glob("data/raw/forecast/*.npz")):
        part = np.load(path)
        names.append(part["names"])
        rain.append(part["rain"])
    names, rain = np.concatenate(names), np.nan_to_num(np.concatenate(rain))
    from pyproj import Transformer
    lcc = Transformer.from_crs(4326, "+proj=lcc +lat_0=38.5 +lon_0=-97.5 +lat_1=38.5 +lat_2=38.5 +R=6371229", always_xy=True)
    x0, y0 = lcc.transform(-73.97, 40.70)
    x, y = lcc.transform(table["longitude"].values, table["latitude"].values)
    row = (HALF - np.round((y - y0) / 3000)).astype(int)
    col = (HALF + np.round((x - x0) / 3000)).astype(int)
    order = {}
    for spot, (storm, hour, wait) in enumerate(names):
        order.setdefault(storm, []).append(spot)
    result = np.zeros((len(table), 5), dtype="float32")
    series = np.zeros((len(table), 24, 3), dtype="float32")
    storm_number = table["storm"].values
    for storm in np.unique(storm_number):
        if storm not in order:
            result[storm_number == storm] = np.nan
            continue
        block = rain[order[storm]]
        for number in np.flatnonzero(storm_number == storm):
            r, c = row[number], col[number]
            here = block[:, r, c]
            around = block[:, r - 4:r + 5, c - 4:c + 5]
            result[number] = [here.sum(), here.max(), around.max(), np.quantile(around.max(axis=0), 0.5), around.sum(axis=0).mean()]
            series[number, :len(here)] = np.stack([here, around.max(axis=(1, 2)), around.mean(axis=(1, 2))], axis=1)
    columns = ["fc_total", "fc_peak", "fc_peak_nearby", "fc_peak_typical", "fc_total_nearby"]
    np.save("data/clean/forecast_series.npy", series)
    return pd.DataFrame(result, columns=columns, index=table.index)


def main():
    table = pd.read_csv("data/clean/table_radar.csv", parse_dates=["start"]).sort_values(["start", "sensor_id"]).reset_index(drop=True)
    table = pd.concat([table, forecast(table)], axis=1)
    clues = corner_clues()
    table = table.merge(clues, on="sensor_id", how="left")
    tide = pd.concat(pd.read_csv(path, skipinitialspace=True) for path in sorted(glob.glob(RAW + "tide_*.csv")))
    tide.columns = [name.strip() for name in tide.columns]
    level = pd.Series(pd.to_numeric(tide["Water Level"], errors="coerce").values, index=pd.to_datetime(tide["Date Time"]))
    level = level[~level.index.duplicated()].sort_index()
    storm = table.groupby("storm").agg(start=("start", "first"), hours=("storm_hours", "first"))
    # High water can block sewer outfalls. Tides can be predicted, so this counts as known beforehand (surge aside).
    storm["tide_high"] = [level[s:s + pd.Timedelta(hours=h)].max() for s, h in zip(storm.start, storm.hours)]
    table["tide_high"] = table["storm"].map(storm["tide_high"])
    month = table["start"].dt.month + table["start"].dt.day / 31
    table["season_sin"], table["season_cos"] = np.sin(month / 6 * np.pi), np.cos(month / 6 * np.pi)
    # Floods already measured at this corner before this storm started.
    table["past_floods"] = table.groupby("sensor_id")["flood"].cumsum() - table["flood"]
    table["past_storms"] = table.groupby("sensor_id").cumcount()
    table["past_rate"] = (table["past_floods"] + 0.3) / (table["past_storms"] + 30)
    table.to_pickle("data/clean/table_all.pkl")
    print(table.shape, "missing forecast", int(table["fc_total"].isna().sum()))
    print("forecast against radar: total r =", round(table["fc_total"].corr(table["radar_total"]), 2),
          " peak hour r =", round(table["fc_peak"].corr(table["radar_peak_1h"]), 2),
          " city-wide peak r =", round(table.groupby("storm").fc_peak_nearby.max().corr(table.groupby("storm").radar_peak_1h.max()), 2))
    clue_names = [name for name in clues.columns if name != "sensor_id"]
    from sklearn.metrics import roc_auc_score
    for name in clue_names + ["tide_high", "past_rate", "fc_total", "fc_peak", "fc_peak_nearby"]:
        good = table[name].notna()
        print(f"   {name:18} missing {1 - good.mean():.0%}  alone AUC {roc_auc_score(table.flood[good], table.loc[good, name]):.2f}")


if __name__ == "__main__":
    main()
