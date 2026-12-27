"""Prepare a blind check of marked spots against sharp images, and score the answers.

python sharp_check.py prepare   # run the saved network on new areas and cut out pictures
python sharp_check.py sheets .  # contact sheets for whoever gives the answers
python sharp_check.py score     # compare check/answers.csv with check/key.csv
"""
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pyproj
import rasterio
import shapely
import torch
from PIL import Image, ImageDraw
from rasterio.enums import Resampling
from rasterio.features import shapes
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

import network
from config import CACHE, FAMILIAR, SHARP_AREAS, bbox
from features import UP, load
from overture import fetch
from run import clean
from sentinel import download

OUT = Path("check")
PICTURES = {True: (40, 12), False: (20, 6)}  # marked and unmarked pictures for familiar and unfamiliar areas
VIEW_M, PIXEL_M = 120, 0.5
BUCKET = "https://maxar-opendata.s3.amazonaws.com/events/"
MOSAIC = "Vivid_Standard_30_e46b4ef6-615b-4b43-bef3-27e97bd42406-APS"
TILE_DEG = 360 / 2 ** 13


def mosaic_tile(lon, lat):
    """Address of the 2022 mosaic tile that holds a point."""
    x, y = int((lon + 180) / TILE_DEG), int((lat + 90) / TILE_DEG)
    key = "".join(str((x >> i & 1) + 2 * (y >> i & 1)) for i in range(12, -1, -1))
    return f"{BUCKET}bangladesh-flooding22/pre/{MOSAIC}/raster_tiles/{MOSAIC}_{key}.tif"


def coast_tile(lon, lat):
    """Address of the March 2023 image tile that holds a point."""
    x, y = pyproj.Transformer.from_crs(4326, 32646, always_xy=True).transform(lon, lat)
    for key in ("033111301000", "033111301001", "033111301002", "033111301003", "033111301020", "033111301021"):
        url = f"{BUCKET}BayofBengal-Cyclone-Mocha-May-23/ard/46/{key}/2023-03-14/1040010082988200-visual.tif"
        with rasterio.open(url) as src:
            b = src.bounds
            if b.left + VIEW_M < x < b.right - VIEW_M and b.bottom + VIEW_M < y < b.top - VIEW_M:
                return url
    return None


def picture(url, crs, x, y):
    # The 2022 mosaic stores its colours as blue, green, red.
    order = (3, 2, 1) if MOSAIC in url else (1, 2, 3)
    n = int(VIEW_M / PIXEL_M)
    with rasterio.open(url) as src, WarpedVRT(
            src, crs=crs, transform=from_origin(x - VIEW_M / 2, y + VIEW_M / 2, PIXEL_M, PIXEL_M),
            width=n, height=n, resampling=Resampling.bilinear) as vrt:
        return np.moveaxis(vrt.read(order, window=Window(0, 0, n, n)), 0, -1)


def brighten(img):
    hi = max(np.percentile(img, 99.5), 60)
    return Image.fromarray((255 * np.clip(img / hi, 0, 1) ** 0.8).astype("uint8"))


def choose_spots(area, net, cut, rng):
    d = load(area)
    flagged = clean(network.predict(net, d) > cut, d)
    left, top = d["grid"][0], d["grid"][3]
    spots = [shapely.geometry.shape(g) for g, _ in
             shapes(flagged.astype("uint8"), mask=flagged, transform=from_origin(left, top, 10 / UP, 10 / UP))]
    tree = shapely.STRtree(spots)
    inside = shapely.box(left + 150, d["grid"][1] + 150, d["grid"][2] - 150, top - 150)
    usable = [s for s in spots if inside.contains(s)]
    marked = [usable[i] for i in rng.permutation(len(usable))]
    # The same outlines moved to unmarked ground 40 to 150 m away, so the checker cannot tell which is which.
    unmarked = []
    for i in rng.permutation(len(usable)):
        a, r = rng.uniform(0, 2 * np.pi), rng.uniform(40, 150)
        s = shapely.affinity.translate(usable[i], r * np.cos(a), r * np.sin(a))
        if len(tree.query(s, predicate="dwithin", distance=10)) == 0 and inside.contains(s):
            unmarked.append(s)
    share = float(flagged.mean())
    return d, marked, unmarked, len(spots), share


def mapped_water(area, crs):
    table = pq.read_table(CACHE / f"water_{area}.parquet", columns=["geometry"])
    to_metres = pyproj.Transformer.from_crs(4326, crs, always_xy=True).transform
    return shapely.STRtree(shapely.transform(shapely.from_wkb(table["geometry"].to_pylist()), to_metres,
                                             interleaved=False))


def prepare():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(7)
    cut = json.loads(Path("results.json").read_text())["cut"]
    rows, info = [], {}
    for area in SHARP_AREAS:
        if not (CACHE / f"{area}.npz").exists():
            download(area)
        if not (CACHE / f"water_{area}.parquet").exists():
            pq.write_table(fetch("base", "water", bbox(area), ["geometry", "sources"]), CACHE / f"water_{area}.parquet")
    for area in SHARP_AREAS:
        d0 = load(area)
        net = network.PondNet(len(d0["image"]))
        net.load_state_dict(torch.load(CACHE / "pondnet.pt", weights_only=True))
        d, marked, unmarked, total, share = choose_spots(area, net.eval(), cut, rng)
        lonlat = pyproj.Transformer.from_crs(d["crs"], 4326, always_xy=True).transform
        find = coast_tile if area == "South coast" else mosaic_tile

        def cut_out(s):
            c = s.representative_point()
            lon, lat = lonlat(c.x, c.y)
            url = find(lon, lat)
            if url is None:
                return None
            img = picture(url, d["crs"], c.x, c.y)
            return None if (img.sum(-1) == 0).mean() > 0.02 else (s, c, lon, lat, img)

        water = mapped_water(area, d["crs"])
        info[area] = dict(spots=total, flagged=round(share, 4), mapped_ponds=int(d["pond_id"].max()))
        for group, want, pool in zip((1, 0), PICTURES[area in FAMILIAR], (marked, unmarked)):
            with ThreadPoolExecutor(12) as ex:
                got = [g for g in ex.map(cut_out, pool[:int(want * 1.5)]) if g][:want]
            rows += [(area, group, len(water.query(g[0], predicate="dwithin", distance=10)) > 0, *g) for g in got]
        print(area, info[area], flush=True)
    key = []
    for n, i in enumerate(rng.permutation(len(rows)), 1):
        area, group, on_map, s, c, lon, lat, img = rows[i]
        brighten(img).save(OUT / f"{n:03}.jpg", quality=88)
        outline = [[round((x - c.x + VIEW_M / 2) / PIXEL_M, 1), round((c.y + VIEW_M / 2 - y) / PIXEL_M, 1)]
                   for x, y in s.exterior.coords]
        key.append(dict(picture=n, area=area, marked=group, on_map=int(on_map), m2=round(s.area), lat=round(lat, 6), lon=round(lon, 6),
                        outline=json.dumps(outline)))
    with open(OUT / "key.csv", "w", newline="") as f:
        w = csv.DictWriter(f, key[0])
        w.writeheader()
        w.writerows(key)
    (OUT / "areas.json").write_text(json.dumps(info, indent=1))


def sheets(folder, across=4, down=4):
    """Contact sheets for the checker: each picture plain, then with the outline. Groups are not shown."""
    with open(OUT / "key.csv") as f:
        key = list(csv.DictReader(f))
    size, per = int(VIEW_M / PIXEL_M), across * down
    for start in range(0, len(key), per):
        page = Image.new("RGB", (across * (2 * size + 14), down * (size + 26)), "white")
        for j, k in enumerate(key[start:start + per]):
            x, y = j % across * (2 * size + 14), j // across * (size + 26)
            img = Image.open(OUT / f"{int(k['picture']):03}.jpg")
            page.paste(img, (x, y + 22))
            ImageDraw.Draw(img).line([tuple(p) for p in json.loads(k["outline"])], fill=(255, 225, 60), width=2)
            page.paste(img, (x + size + 2, y + 22))
            ImageDraw.Draw(page).text((x + 4, y + 2), k["picture"], fill="black", font_size=17)
        page.save(Path(folder) / f"sheet_{start // per + 1:02}.png")


ANSWERS = ("pond", "open water", "wet land", "not water", "unsure")


def interval(k, n, z=1.96):
    """95% Wilson interval for a share, in percent."""
    p, mid = k / n, (k / n + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(100 * (mid - half)), round(100 * (mid + half))]


def score():
    with open(OUT / "key.csv") as f:
        key = list(csv.DictReader(f))
    with open(OUT / "answers.csv") as f:
        answers = {r["picture"]: r["answer"] for r in csv.DictReader(f)}
    result = {}
    for name, areas in [("familiar", list(FAMILIAR)), ("unfamiliar", [a for a in SHARP_AREAS if a not in FAMILIAR])]:
        for group in ("1", "0"):
            rows = [k for k in key if k["marked"] == group and k["area"] in areas]
            got = [answers[k["picture"]] for k in rows]
            count = {a: got.count(a) for a in ANSWERS}
            result[f"{name}, {'marked' if group == '1' else 'unmarked'}"] = dict(
                pictures=len(got), **count,
                ponds_not_on_map=sum(a == "pond" and k["on_map"] == "0" for a, k in zip(got, rows)),
                pond_percent=round(100 * count["pond"] / len(got)),
                pond_interval=interval(count["pond"], len(got)))
    result["by area, marked"] = {
        a: {w: sum(answers[k["picture"]] == w for k in key if k["marked"] == "1" and k["area"] == a) for w in ANSWERS}
        for a in SHARP_AREAS}
    (OUT / "score.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "sheets":
        sheets(sys.argv[2])
    elif sys.argv[1] == "score":
        score()
