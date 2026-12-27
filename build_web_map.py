"""Write the files used by the browser map in docs/. Run run.py first."""
import json

import numpy as np
import pyarrow.parquet as pq
import shapely
from PIL import Image
from rasterio.features import shapes

from config import AREAS, CACHE
from features import load, project
from homes_map import MAX_POND_M2, MIN_POND_M2

MAX_M = 100  # distances above this are stored as this value


def rings(polygons, left, top):
    """Outer outlines as flat lists of whole metres from the top-left corner."""
    out = []
    for p in shapely.get_parts(polygons):
        xy = shapely.get_coordinates(p.exterior)
        out.append(np.c_[xy[:, 0] - left, top - xy[:, 1]].round().astype(int).ravel().tolist())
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
    _, distance = shapely.STRtree(ponds).query_nearest(homes, return_distance=True, all_matches=False)
    centre = shapely.get_coordinates(shapely.centroid(homes))
    # Rounded up, so a building at 20.3 m is not counted as within 20 m.
    points = np.c_[centre[:, 0] - left, top - centre[:, 1], np.minimum(np.ceil(distance), MAX_M)]

    pred = np.load(CACHE / f"pred_{area}.npz")
    flagged = (pred["prob"] > pred["cut"]).astype("uint8")
    found = [shapely.geometry.shape(g) for g, _ in shapes(flagged, mask=flagged > 0)]
    found = shapely.transform(np.array(found), lambda c: np.c_[left + c[:, 0] * 10, top - c[:, 1] * 10])

    rgb = np.stack([d["x"][b] for b in (2, 1, 0)], -1)
    lo, hi = np.percentile(rgb[~d["no_image"]], (1, 99.5), axis=0)
    image = (np.clip((rgb - lo) / (hi - lo), 0, 1) ** 0.8 * 255).astype("uint8")
    Image.fromarray(image).save(f"docs/data/{area}.png")

    data = dict(width=cols * 10, height=rows * 10, ponds=rings(shapely.simplify(ponds, 1), left, top),
                flagged=rings(found, left, top), homes=points.round().astype(int).ravel().tolist(),
                precision=round(result["model"]["precision"], 2), recall=round(result["model"]["recall"], 2))
    with open(f"docs/data/{area}.js", "w") as f:
        f.write(f"NearWater.add({json.dumps(area)}, {json.dumps(data, separators=(',', ':'))});\n")
    print(area, len(data["ponds"]), "ponds,", len(homes), "buildings,", int((points[:, 2] <= 20).sum()), "within 20 m")


if __name__ == "__main__":
    with open("results.json") as f:
        results = {r["area"]: r for r in json.load(f)}
    for area in AREAS:
        build(area, results[area])
