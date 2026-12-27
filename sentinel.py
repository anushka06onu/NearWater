"""Download two cloud-free Sentinel-2 dates for each study area."""
import xml.etree.ElementTree as ET

import mgrs
import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

from config import AREAS, CACHE, SIZE_DEG, bbox

BUCKET = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/"
BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]
SEASONS = [[("2025", "11"), ("2025", "12")], [("2026", "2"), ("2026", "3")]]
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


def scenes(area, months):
    x, y = AREAS[area]
    code = mgrs.MGRS().toMGRS(y + SIZE_DEG / 2, x + SIZE_DEG / 2, MGRSPrecision=0)
    tile = f"{int(code[:-3])}/{code[-3]}/{code[-2:]}"
    for year, month in months:
        prefix = f"sentinel-s2-l2a-cogs/{tile}/{year}/{month}/"
        r = requests.get(BUCKET, params={"list-type": 2, "prefix": prefix, "delimiter": "/"}, timeout=60)
        r.raise_for_status()
        for e in ET.fromstring(r.content).iter(NS + "CommonPrefixes"):
            folder = e.find(NS + "Prefix").text
            name = folder.rstrip("/").split("/")[-1]
            meta = requests.get(f"{BUCKET}{folder}{name}.json", timeout=60)
            if meta.ok:
                p = meta.json()["properties"]
                if p.get("s2:nodata_pixel_percentage", 0) < 40:
                    yield p.get("eo:cloud_cover", 100), name, folder


def download(area):
    CACHE.mkdir(exist_ok=True)
    layers, names, grid = [], [], None
    for months in SEASONS:
        cloud, name, folder = min(scenes(area, months))
        names.append(name)
        for band in BANDS:
            with rasterio.open(f"{BUCKET}{folder}{band}.tif") as src:
                if grid is None:
                    w, s, e, n = transform_bounds(4326, src.crs, *bbox(area))
                    left, bottom = np.floor(w / 20) * 20, np.floor(s / 20) * 20
                    cols, rows = int((e - left) // 20 * 2), int((n - bottom) // 20 * 2)
                    grid = (left, bottom, left + cols * 10, bottom + rows * 10)
                    b = src.bounds
                    if grid[0] < b.left or grid[1] < b.bottom or grid[2] > b.right or grid[3] > b.top:
                        raise ValueError(f"{area} crosses the edge of its satellite tile")
                    crs = str(src.crs)
                layers.append(src.read(1, window=from_bounds(*grid, src.transform),
                                       out_shape=(rows, cols), resampling=Resampling.bilinear))
    np.savez(CACHE / f"{area}.npz", bands=np.array(layers), grid=grid, crs=crs, scenes=names)
    return names
