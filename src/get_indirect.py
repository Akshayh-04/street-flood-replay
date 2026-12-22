"""Indirect data: stand-ins for things New York does not publish (pipe age, litter, blocked outfalls, paving)."""
import os
import sys
import requests

NYC = "https://data.cityofnewyork.us/resource/"
OUT = "data/raw/indirect/"


def save(name, url, params):
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(OUT + name):
        return
    reply = requests.get(url, params=params, timeout=280)
    reply.raise_for_status()
    with open(OUT + name, "wb") as file:
        file.write(reply.content)
    print(name, round(len(reply.content) / 1e6, 1), "MB", flush=True)


JOBS = {
    "lots": lambda: save("lots.csv", NYC + "64uk-42ks.csv", {
        "$select": "latitude,longitude,yearbuilt,lotarea,bldgarea,numfloors,landuse", "$limit": 1000000}),
    "trees": lambda: save("trees.csv", NYC + "uvpi-gqnh.csv", {
        "$select": "latitude,longitude,spc_latin,tree_dbh", "$where": "status='Alive'", "$limit": 800000}),
    "streets": lambda: save("streets.geojson", NYC + "inkn-q76z.geojson", {
        "$select": "the_geom,streetwidth,rw_type,trafdir,number_travel_lanes,posted_speed", "$limit": 200000}),
    "paving": lambda: save("paving.geojson", NYC + "6yyb-pb25.geojson", {"$limit": 400000}),
    "green": lambda: save("green.csv", NYC + "df32-vzax.csv", {"$limit": 50000}),
    "litter": lambda: save("litter.csv", NYC + "erm2-nwe9.csv", {
        "$select": "round(latitude,3) as lat,round(longitude,3) as lon,count(*) as n", "$group": "lat,lon", "$limit": 300000,
        "$where": "complaint_type in('Dirty Condition','Dirty Conditions','Illegal Dumping') and created_date<'2021-01-01'"}),
    "breaks": lambda: save("breaks.csv", NYC + "erm2-nwe9.csv", {
        "$select": "latitude,longitude,created_date", "$limit": 300000,
        "$where": "descriptor in('Cave-in','Defective Sewer Repair','Street Cave-In')"}),
    "tide": lambda: [save(f"tide_{year}.csv", "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter", {
        "begin_date": f"{year}0101", "end_date": f"{year}1231" if year < 2026 else "20261215", "station": "8518750",
        "product": "hourly_height", "datum": "MHHW", "time_zone": "lst_ldt", "units": "english", "format": "csv"})
        for year in range(2021, 2027)],
}
JOBS[sys.argv[1]]()
