"""Download the city's flood map and land elevation (10 m grid)."""
import os
import time
import requests

RAW = "data/raw"
MAP = "https://data.cityofnewyork.us/download/9i7c-xyvv/application%2Fzip"
ELEVATION = ("https://elevation.nationalmap.gov/arcgis/rest/services/"
             "3DEPElevation/ImageServer/exportImage")
SIZE = 25000


def is_tiff(path):
    if not os.path.exists(path):
        return False
    with open(path, "rb") as file:
        return file.read(2) in (b"II", b"MM")


def get_elevation(x, y):
    path = f"{RAW}/elev_{x}_{y}.tif"
    params = {"bbox": f"{x},{y},{x + SIZE},{y + SIZE}", "bboxSR": 26918, "imageSR": 26918,
              "size": "2500,2500", "format": "tiff", "pixelType": "F32",
              "interpolation": "RSP_BilinearInterpolation", "f": "image"}
    for attempt in range(4):
        if is_tiff(path):
            print(path, "ok")
            return
        response = requests.get(ELEVATION, params=params, timeout=100)
        with open(path, "wb") as file:
            file.write(response.content)
        time.sleep(3)
    if not is_tiff(path):
        raise RuntimeError("Could not download " + path)
    print(path, "ok")


if not os.path.exists(f"{RAW}/flood_map.zip"):
    with open(f"{RAW}/flood_map.zip", "wb") as file:
        file.write(requests.get(MAP, timeout=170).content)
for x in (560000, 585000):
    for y in (4480000, 4505000):
        get_elevation(x, y)
