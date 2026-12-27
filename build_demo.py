"""Write the live demo (network weights and ten places from the final test) and the picture list of the review page."""
import base64
import csv
import json

import numpy as np
import torch
from rasterio.features import shapes

import network
from config import FRESH, MODEL, bbox
from features import FINE, load

SHOW, EDGE = 96, 8   # satellite pixels shown, and extra ones around them so the border is predicted well
SIZE = SHOW + 2 * EDGE


def b64(a):
    return base64.b64encode(a.tobytes()).decode()


def fold(net):
    """Every convolution as (weights, bias), with batch normalisation folded in."""
    out, modules = [], [m for m in net.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.BatchNorm2d))]
    for i, m in enumerate(modules):
        if isinstance(m, torch.nn.BatchNorm2d):
            continue
        w, b = m.weight, m.bias if m.bias is not None else torch.zeros(m.out_channels)
        if i + 1 < len(modules) and isinstance(modules[i + 1], torch.nn.BatchNorm2d):
            n = modules[i + 1]
            scale = n.weight / torch.sqrt(n.running_var + n.eps)
            w, b = w * scale[:, None, None, None], n.bias + (b - n.running_mean) * scale
        out.append((w.detach().numpy(), b.detach().numpy()))
    return out


def outlines(mask, scale):
    """Outer outlines in metres from the top-left corner of the shown window."""
    return [[round(v * scale, 1) for xy in g["coordinates"][0] for v in xy]
            for g, _ in shapes(mask.astype("uint8"), mask=mask)]


def window(d):
    """The window with the most mapped ponds. The rule is the same for every place, whatever the network does there."""
    rows, cols = d["share"].shape
    best = (-1,)
    for r in range(EDGE, rows - SHOW - EDGE, 8):
        for c in range(EDGE, cols - SHOW - EDGE, 8):
            n = len(np.unique(d["pond_id"][r * FINE:(r + SHOW) * FINE, c * FINE:(c + SHOW) * FINE]))
            if n > best[0]:
                best = (n, r, c)
    return best[1:]


def main():
    weights = None
    places = []
    for i, area in enumerate(FRESH):
        d = load(area)
        if weights is None:
            net = network.PondNet(len(d["image"]))
            net.load_state_dict(torch.load(MODEL, weights_only=True))
            weights = fold(net.eval())
        r, c = window(d)
        x = d["image"][:, r - EDGE:r + SHOW + EDGE, c - EDGE:c + SHOW + EDGE]
        small = np.round(x * 127 / 5).astype("int8")  # the inputs are between -5 and 5
        rgb = d["rgb"][:, r:r + SHOW, c:c + SHOW]
        lo, hi = np.percentile(rgb, (1, 99.5), axis=(1, 2))[:, :, None, None]
        image = (np.clip((rgb - lo) / (hi - lo), 0, 1) ** 0.8 * 255).astype("uint8").transpose(1, 2, 0)
        ponds = outlines(d["pond_id"][r * FINE:(r + SHOW) * FINE, c * FINE:(c + SHOW) * FINE] > 0, 10 / FINE)
        west, south, east, north = bbox(area)
        rows, cols = d["share"].shape
        place = dict(lat=round(north - (r + SHOW / 2) / rows * (north - south), 3),
                     lon=round(west + (c + SHOW / 2) / cols * (east - west), 3))
        with open(f"docs/data/place{i + 1}.js", "w") as f:
            f.write(f"Demo.place({i}, {json.dumps(dict(input=b64(small), image=b64(image), ponds=ponds), separators=(',', ':'))});\n")
        places.append(place)
        print(area, place)
    with open("results.json") as f:
        cut = json.load(f)["cut"]
    layers = [dict(shape=list(w.shape), w=b64(w.astype("<f2")), b=b64(b.astype("<f4"))) for w, b in weights]
    with open("docs/data/network.js", "w") as f:
        f.write(f"Demo.network({json.dumps(dict(cut=round(cut, 2), show=SHOW, edge=EDGE, layers=layers, places=places), separators=(',', ':'))});\n")

    # The review page gets the outlines only, never which spots were flagged or how they were labelled before.
    with open("check/third/key.csv") as f:
        pictures = {k["picture"]: json.loads(k["outline"]) for k in csv.DictReader(f)}
    with open("docs/data/review.js", "w") as f:
        f.write(f"const PICTURES = {json.dumps(pictures, separators=(',', ':'))};\n")


if __name__ == "__main__":
    main()
