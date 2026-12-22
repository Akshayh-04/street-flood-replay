"""Draw the city from open data so the page needs no map service or key."""
import json
import geopandas as gpd
import pandas as pd
import requests

reply = requests.get("https://data.cityofnewyork.us/resource/gthc-hcne.geojson", timeout=100)
reply.raise_for_status()
land = gpd.GeoDataFrame.from_features(reply.json(), crs=4326).to_crs(26918)
land["geometry"] = land.simplify(40)
streets = gpd.read_file("data/raw/indirect/streets.geojson").to_crs(26918)
width = pd.to_numeric(streets["streetwidth"], errors="coerce")
kind = pd.to_numeric(streets["rw_type"], errors="coerce")
main_roads = streets[(kind == 2) | (width >= 60)]
joined = gpd.GeoSeries([main_roads.union_all()], crs=26918).line_merge().explode()
joined = joined[joined.length > 150].simplify(15)


def save(shapes):
    text = gpd.GeoDataFrame(geometry=gpd.GeoSeries([shapes.union_all()], crs=26918)).to_crs(4326)
    text["geometry"] = text["geometry"].set_precision(0.0001)
    return json.loads(text.to_json())["features"][0]["geometry"]


with open("site/city.js", "w") as file:
    file.write("const CITY = " + json.dumps({"land": save(land), "roads": save(joined)}, separators=(",", ":")) + ";\n")
print("saved", len(joined), "roads")
