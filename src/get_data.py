"""Download the public data. Raw files are saved once and never edited."""
import os
import sys
import time
import requests

RAW = "data/raw"
NYC = "https://data.cityofnewyork.us/resource/"
RAIN = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"


def save(name, response):
    response.raise_for_status()
    path = os.path.join(RAW, name)
    with open(path, "w") as file:
        file.write(response.text)
    print(name, round(os.path.getsize(path) / 1e6, 2), "MB")


def get_table(name, table_id, params):
    if os.path.exists(os.path.join(RAW, name)):
        print(name, "already here")
        return
    response = requests.get(NYC + table_id + ".csv", params=params, timeout=170)
    save(name, response)


def get_complaints(year):
    where = (
        "agency='DEP' and descriptor in("
        "'Street Flooding (SJ)','Flooding on Street','Highway Flooding (SH)','Flooding on Highway',"
        "'Catch Basin Clogged/Flooding (Use Comments) (SC)','Catch Basin Clogged',"
        "'Sewer Backup (Use Comments) (SA)')"
        f" and created_date>='{year}-01-01' and created_date<'{year + 1}-01-01'"
    )
    params = {
        "$select": "unique_key,created_date,descriptor,latitude,longitude,incident_zip,borough",
        "$where": where,
        "$limit": 200000,
    }
    get_table(f"complaints_{year}.csv", "erm2-nwe9", params)


def get_rain(year):
    name = f"rain_{year}.csv"
    if os.path.exists(os.path.join(RAW, name)):
        print(name, "already here")
        return
    params = {
        "station": ["NYC", "JFK", "LGA", "EWR"], "data": "p01i",
        "year1": year, "month1": 1, "day1": 1, "year2": year + 1, "month2": 1, "day2": 1,
        "tz": "America/New_York", "format": "onlycomma", "report_type": ["3", "4"],
        "missing": "empty", "trace": "0.0001",
    }
    save(name, requests.get(RAIN, params=params, timeout=170))


def main(part):
    if part == "city":
        get_table("flood_events.csv", "aq7i-eu5q", {
            "$select": "sensor_id,sensor_name,flood_start_time,flood_end_time,max_depth_inches,"
                       "onset_time_mins,drain_time_mins,duration_mins,duration_above_4_inches_mins",
            "$limit": 50000})
        get_table("sensors.csv", "kb2e-tjy3", {"$limit": 5000})
        get_table("catch_basins.csv", "2w2g-fk3i", {"$limit": 300000})
    if part == "complaints":
        for year in range(2020, 2027):
            get_complaints(year)
    if part == "rain":
        for year in range(2020, 2027):
            get_rain(year)
            time.sleep(2)


main(sys.argv[1])
