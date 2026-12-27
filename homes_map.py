"""Count buildings near mapped ponds and draw a sample map for one area."""
import json
import sys

import numpy as np
import pyarrow.parquet as pq
import shapely
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion

from config import AREAS, CACHE
from features import UP, load, project

NEAR_M = 20
MIN_POND_M2, MAX_POND_M2 = 100, 20000  # leaves out puddles, rivers and very large farms


def near_ponds(area, d):
    def read(name):
        raw = pq.read_table(CACHE / f"{name}_{area}.parquet")["geometry"].to_numpy(zero_copy_only=False)
        return project(shapely.from_wkb(raw), d["crs"])
    water, homes = read("water"), read("homes")
    size = shapely.area(water)
    ponds = water[(size >= MIN_POND_M2) & (size < MAX_POND_M2)]
    tree = shapely.STRtree(ponds)
    hit = tree.query(homes, predicate="dwithin", distance=NEAR_M)[0]
    near = np.zeros(len(homes), bool)
    near[hit] = True
    return homes, near


def draw(area, d, homes, near, scale=6, crop=180):
    pred = np.load(CACHE / f"pred_{area}.npz")
    rows, cols = d["share"].shape
    r0, c0 = (rows - crop) // 2, (cols - crop) // 2
    s = np.s_[r0:r0 + crop, c0:c0 + crop]
    rgb = np.moveaxis(d["rgb"], 0, -1)[s]
    lo, hi = np.percentile(rgb, (1, 99.5), axis=(0, 1))
    img = (np.clip((rgb - lo) / (hi - lo), 0, 1) ** 0.8 * 255).astype("uint8")
    img = np.kron(img, np.ones((scale, scale, 1), "uint8"))
    fine = np.s_[r0 * UP:(r0 + crop) * UP, c0 * UP:(c0 + crop) * UP]
    for mask, colour in ((pred["flagged"][fine], (0, 229, 255)), (d["fine_share"][fine] >= 0.5, (255, 214, 0))):
        big = np.kron(mask, np.ones((scale // UP, scale // UP), bool))
        img[big & ~binary_erosion(big)] = colour
    im = Image.new("RGB", (crop * scale, crop * scale + 40), "white")
    im.paste(Image.fromarray(img), (0, 0))
    pen, c = ImageDraw.Draw(im), shapely.centroid(homes[near])
    for x, y in zip(shapely.get_x(c), shapely.get_y(c)):
        px, py = ((x - d["grid"][0]) / 10 - c0) * scale, ((d["grid"][3] - y) / 10 - r0) * scale
        if 0 <= px < crop * scale and 0 <= py < crop * scale - 2:
            pen.rectangle((px - 1, py - 1, px + 1, py + 1), fill=(255, 60, 60))
    x = 10
    for colour, text in (((255, 214, 0), "Pond in the open map"), ((0, 229, 255), "Flagged by the model"),
                         ((255, 60, 60), f"Building within {NEAR_M} m of a mapped pond")):
        pen.rectangle((x, crop * scale + 13, x + 14, crop * scale + 27), fill=colour, outline="black")
        pen.text((x + 22, crop * scale + 11), text, fill="black", font_size=15)
        x += 60 + int(pen.textlength(text, font_size=15))
    im.save("sample_map.png")


if __name__ == "__main__":
    show = sys.argv[1] if len(sys.argv) > 1 else "Banshkhali"
    out = {}
    for area in AREAS:
        d = load(area)
        homes, near = near_ponds(area, d)
        out[area] = dict(buildings=len(homes), near_pond=int(near.sum()), share=round(float(near.mean()), 3))
        if area == show:
            draw(area, d, homes, near)
    print(json.dumps(out, indent=1))
