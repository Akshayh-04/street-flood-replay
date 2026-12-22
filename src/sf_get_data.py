"""Download San Francisco data. Raw files are saved once and never edited."""
import os
import sys
import requests

OUT = "data/raw/sf/"
SF = "https://data.sf.gov/resource/"
RAIN = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
ELEVATION = ("https://elevation.nationalmap.gov/arcgis/rest/services/"
             "3DEPElevation/ImageServer/exportImage")


def save(name, url, params):
    if os.path.exists(OUT + name):
        print(name, "already here")
        return
    response = requests.get(url, params=params, timeout=280)
    response.raise_for_status()
    if name.endswith(".tif") and response.content[:2] not in (b"II", b"MM"):
        raise RuntimeError("Elevation server did not send a picture")
    with open(OUT + name, "wb") as file:
        file.write(response.content)
    print(name, round(len(response.content) / 1e6, 2), "MB")


def main(part):
    if part == "calls":
        save("calls.csv", SF + "vw6y-z8j6.csv", {
            "$select": "service_request_id,requested_datetime,service_subtype,service_details,status_notes,lat,long",
            "$where": "lower(service_subtype) in('flooding','catch_basin') and service_name in('Sewer','Sewer Issues')",
            "$limit": 100000})
        save("addresses.csv", SF + "vw6y-z8j6.csv", {
            "$select": "requested_datetime,address,lat,long",
            "$where": "lower(service_subtype)='flooding' and lower(service_details) like '%street%'",
            "$limit": 100000})
    if part == "habit":  # how often people on each block call 311 about anything on the street
        save("cleaning_calls.csv", SF + "vw6y-z8j6.csv", {
            "$select": "lat,long,count(*) as n", "$group": "lat,long", "$limit": 500000,
            "$where": "service_name='Street and Sidewalk Cleaning' and requested_datetime "
                      "between '2018-01-01' and '2019-12-31'"})
    if part == "city":
        save("drains.csv", SF + "jtgq-b7c5.csv", {"$select": "drain_type,system_use,location", "$limit": 100000})
        save("trees.csv", SF + "tkzw-k3nq.csv", {
            "$select": "species,planteddate,mapdbh,latitude,longitude", "$limit": 400000})
        save("flood_zone.geojson", SF + "jzu3-4yxp.geojson", {"$limit": 50000})
        save("sweeping.geojson", SF + "yhqp-riqs.geojson", {"$limit": 100000})
        save("elevation.tif", ELEVATION, {
            "bbox": "542000,4172000,556000,4186000", "bboxSR": 26910, "imageSR": 26910, "size": "2800,2800",
            "format": "tiff", "pixelType": "F32", "interpolation": "RSP_BilinearInterpolation", "f": "image"})
    if part == "rain":
        for first in range(2008, 2027, 4):
            save(f"rain_{first}.csv", RAIN, {
                "station": ["SFO", "OAK"], "data": "p01i", "year1": first, "month1": 1, "day1": 1,
                "year2": min(first + 4, 2027), "month2": 1, "day2": 1, "tz": "America/Los_Angeles",
                "format": "onlycomma", "report_type": ["3", "4"], "missing": "empty", "trace": "0.0001"})


main(sys.argv[1])
