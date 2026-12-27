"""Download four clear dry-season Sentinel-2 dates for each study area."""
import xml.etree.ElementTree as ET

import mgrs
import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

from config import BANDS, CACHE, SIZE_DEG, bbox

BUCKET = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/"
SEASONS = [[("2025", "11")], [("2025", "12")], [("2026", "1")], [("2026", "2"), ("2026", "3")]]
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


def scenes(area, months):
    x, y = bbox(area)[:2]
    code = mgrs.MGRS().toMGRS(y + SIZE_DEG / 2, x + SIZE_DEG / 2, MGRSPrecision=0)
    # Tiles crossing 24 degrees north are named after the band south of it.
    band = "Q" if code[-3] == "R" and y < 24.4 and code[-1] in "LM" else code[-3]
    tile = f"{int(code[:-3])}/{band}/{code[-2:]}"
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
                # Mostly empty tiles go last. pick_scene also checks the area itself.
                empty = p.get("s2:nodata_pixel_percentage", 0) >= 40
                yield p.get("eo:cloud_cover", 100) + 100 * empty, name, folder


def read(path, grid, shape):
    with rasterio.open(BUCKET + path) as src:
        return src.read(1, window=from_bounds(*grid, src.transform), out_shape=shape, resampling=Resampling.bilinear)


def make_grid(area, path):
    """A 10 m pixel grid covering the area, lined up with the 20 m bands."""
    with rasterio.open(BUCKET + path) as src:
        w, s, e, n = transform_bounds(4326, src.crs, *bbox(area))
        left, bottom = np.floor(w / 20) * 20, np.floor(s / 20) * 20
        cols, rows = int((e - left) // 20 * 2), int((n - bottom) // 20 * 2)
        grid = (left, bottom, left + cols * 10, bottom + rows * 10)
        b = src.bounds
        if grid[0] < b.left or grid[1] < b.bottom or grid[2] > b.right or grid[3] > b.top:
            raise ValueError(f"{area} crosses the edge of its satellite tile")
        return grid, (rows, cols), str(src.crs)


def pick_scene(area, months, grid, shape):
    """Clearest scene that really covers the area. A pass can miss part of its tile."""
    best = (0, None)
    for cloud, name, folder in sorted(scenes(area, months))[:6]:
        covered = (read(f"{folder}B03.tif", grid, shape) > 0).mean()
        if covered > best[0]:
            best = (covered, (cloud, name, folder))
        if covered > 0.99:
            break
    if best[1] is None:
        raise ValueError(f"No scene covers {area} in {months}")
    return best


def download(area):
    CACHE.mkdir(exist_ok=True)
    first = min(scenes(area, SEASONS[0]))
    grid, shape, crs = make_grid(area, f"{first[2]}B03.tif")
    layers, names, clouds, coverage = [], [], [], []
    for months in SEASONS:
        covered, (cloud, name, folder) = pick_scene(area, months, grid, shape)
        names.append(name)
        clouds.append(cloud - 100 if cloud > 100 else cloud)
        coverage.append(covered)
        layers += [read(f"{folder}{band}.tif", grid, shape) for band in BANDS]
    np.savez(CACHE / f"{area}.npz", bands=np.array(layers), grid=grid, crs=crs,
             scenes=names, clouds=clouds, coverage=coverage)
    return names, [round(float(c), 2) for c in coverage]
