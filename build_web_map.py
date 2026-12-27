"""Write the files used by the website in docs/. Run run.py first."""
import json

import numpy as np
import pyarrow.parquet as pq
import pyproj
import shapely
from PIL import Image
from rasterio.features import shapes
from rasterio.transform import from_origin

from config import AREAS, CACHE, bbox
from features import UP, load, project
from homes_map import MAX_POND_M2, MIN_POND_M2, NEAR_M

MAX_M = 100  # distances above this are stored as this value
BLOCK_M = 500  # size of the squares in the "where to look first" list
TOP = 10


def rings(polygons, left, top):
    """Outer outlines as flat lists of whole metres from the top-left corner."""
    out = []
    for p in shapely.get_parts(polygons):
        xy = shapely.get_coordinates(p.exterior)
        out.append(np.c_[xy[:, 0] - left, top - xy[:, 1]].round().astype(int).ravel().tolist())
    return out


def rank_blocks(points, ponds, left, top, to_lonlat):
    """The 500 m squares with the most buildings within 20 m of a mapped pond."""
    near = points[points[:, 2] <= NEAR_M]
    block, count = np.unique((near[:, :2] // BLOCK_M).astype(int), axis=0, return_counts=True)
    centre = shapely.get_coordinates(shapely.centroid(ponds))
    pond_block = (np.c_[centre[:, 0] - left, top - centre[:, 1]] // BLOCK_M).astype(int)
    out = []
    for i in np.argsort(-count, kind="stable")[:TOP]:
        c, r = block[i]
        lon, lat = to_lonlat(left + (c + 0.5) * BLOCK_M, top - (r + 0.5) * BLOCK_M)
        out.append(dict(x=int(c * BLOCK_M), y=int(r * BLOCK_M), near=int(count[i]),
                        ponds=int((pond_block == block[i]).all(1).sum()), lat=round(lat, 5), lon=round(lon, 5)))
    return out


def build(area, result):
    d = load(area)
    left, top = d["grid"][0], d["grid"][3]
    rows, cols = d["share"].shape

    def read(name):
        raw = pq.read_table(CACHE / f"{name}_{area}.parquet")["geometry"].to_numpy(zero_copy_only=False)
        return project(shapely.from_wkb(raw), d["crs"])

    water, homes = read("water"), read("homes")
    size = shapely.area(water)
    ponds = water[(size >= MIN_POND_M2) & (size < MAX_POND_M2)]
    centre = shapely.get_coordinates(shapely.centroid(homes))
    points = np.c_[centre[:, 0] - left, top - centre[:, 1], np.zeros(len(homes))]
    # Rounded up, so a building at 20.3 m is not counted as within 20 m.
    distance = shapely.STRtree(ponds).query_nearest(homes, return_distance=True, all_matches=False)[1]
    points[:, 2] = np.minimum(np.ceil(distance), MAX_M)
    points = points.round().astype(int)

    flagged = np.load(CACHE / f"pred_{area}.npz")["flagged"].astype("uint8")
    cell = from_origin(left, top, 10 / UP, 10 / UP)
    spots = np.array([shapely.geometry.shape(g) for g, _ in shapes(flagged, mask=flagged > 0, transform=cell)])
    # A spot well away from any mapped water may be a pond that the open map misses.
    far = np.ones(len(spots), bool)
    far[shapely.STRtree(water).query(spots, predicate="dwithin", distance=10)[0]] = False
    far &= shapely.area(spots) < MAX_POND_M2

    rgb = np.moveaxis(d["rgb"], 0, -1)
    lo, hi = np.percentile(rgb[~d["no_image"]], (1, 99.5), axis=0)
    image = (np.clip((rgb - lo) / (hi - lo), 0, 1) ** 0.8 * 255).astype("uint8")
    Image.fromarray(image).save(f"docs/data/{area}.png")

    to_lonlat = pyproj.Transformer.from_crs(d["crs"], 4326, always_xy=True).transform
    data = dict(width=cols * 10, height=rows * 10, ponds=rings(shapely.simplify(ponds, 1), left, top),
                matched=rings(shapely.simplify(spots[~far], 2), left, top),
                unmapped=rings(shapely.simplify(spots[far], 2), left, top),
                homes=points.ravel().tolist(), blocks=rank_blocks(points, ponds, left, top, to_lonlat),
                spotsRight=round(result["model"]["spots_right"], 2), pondsFound=round(result["model"]["ponds_found"], 2))
    with open(f"docs/data/{area}.js", "w") as f:
        f.write(f"NearWater.add({json.dumps(area)}, {json.dumps(data, separators=(',', ':'))});\n")
    near = int((points[:, 2] <= NEAR_M).sum())
    print(area, len(data["ponds"]), "ponds,", int(far.sum()), "possible new,", len(homes), "buildings,", near, "near")
    west, south, east, north = bbox(area)
    return dict(name=area, buildings=len(homes), near=near, ponds=len(data["ponds"]), unmapped=int(far.sum()),
                lat=round((south + north) / 2, 3), lon=round((west + east) / 2, 3))


if __name__ == "__main__":
    with open("results.json") as f:
        results = json.load(f)["areas"]
    areas = [build(r["area"], r) for r in results]
    with open("check/third/score.json") as f:
        check = json.load(f)
    with open("check/first/score.json") as f:
        check["before"] = json.load(f)
    with open("baselines.json") as f:
        trees = [r["trees"] for r in json.load(f)["areas"]]
    sizes = [s for r in trees for s in r["by_size"].values()]
    check["trees_found"] = sum(s["found"] for s in sizes) / sum(s["ponds"] for s in sizes)
    with open("fresh_test.json") as f:
        fresh = json.load(f)
    final = dict(summary=fresh["summary"], places=[
        dict(ponds=sum(s["ponds"] for s in a["network"]["by_size"].values()), right=a["network"]["spots_right"],
             model=a["network"]["ponds_found"], simple=a["ndwi"]["ponds_found"]) for a in fresh["areas"]])
    with open("docs/data/summary.js", "w") as f:
        f.write(f"const SUMMARY = {json.dumps(dict(areas=areas, results=results, check=check, final=final), separators=(',', ':'))};\n")
