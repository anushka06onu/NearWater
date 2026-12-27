"""Compare the network with two stronger baselines than NDWI, on the same five test areas.

1. Gradient-boosted trees, trained on the same areas and labels, that see each pixel and the average around it.
2. The water class of ESA WorldCover 2021, a published land cover map with 10 m pixels.
"""
import json

import numpy as np
from scipy.ndimage import uniform_filter
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

import network
from config import AREAS, CACHE, CHECK, EXTRA, LAND, LAND_CHECK
from features import UP, load
from landcover import download_cover
from run import choose_cut, clean, scores, usable

PER_AREA = 15000  # training pixels taken from each area
WATER = 80        # water class in ESA WorldCover


def inputs(d):
    around = np.stack([uniform_filter(c, 5) for c in d["image"]])
    return np.concatenate([d["image"], around]).reshape(2 * len(d["image"]), -1).T


def sample(area, rng):
    d = load(area)
    shape = d["share"].shape
    trusted = d["fine_weight"].reshape(shape[0], UP, shape[1], UP).min((1, 3)) > 0
    water = d["fine_share"].reshape(shape[0], UP, shape[1], UP).mean((1, 3)) >= 0.5
    known = np.flatnonzero(trusted)
    # Half water where there is enough, so small ponds are not swamped by dry land.
    wet, dry = known[water.ravel()[known]], known[~water.ravel()[known]]
    n = min(len(wet), PER_AREA // 2)
    chosen = np.r_[rng.choice(wet, n, replace=False), rng.choice(dry, min(len(dry), PER_AREA - n), replace=False)]
    return inputs(d)[chosen], water.ravel()[chosen]


def fit_trees():
    """Train the trees and return a function that gives the chance of water on the 5 m grid."""
    rng = np.random.default_rng(0)
    parts = [sample(a, rng) for a in EXTRA | LAND if a not in CHECK + LAND_CHECK]
    x, y = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    trees = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0).fit(x, y)
    return lambda d: network.enlarge(trees.predict_proba(inputs(d))[:, 1].reshape(d["share"].shape))


def main():
    predict = fit_trees()
    check = {a: load(a) for a in CHECK}
    cut = choose_cut({a: predict(d) for a, d in check.items()}, check)
    result = dict(trees_cut=cut, areas=[])
    for area in AREAS:
        d = load(area)
        prob = predict(d)
        if not (CACHE / f"cover_{area}.npy").exists():
            download_cover(area)
        published = np.kron(np.load(CACHE / f"cover_{area}.npy") == WATER, np.ones((UP, UP), bool))
        ok, truth = usable(d), d["fine_share"] >= 0.5
        trees_flagged = clean(prob > cut, d)
        # The network at exactly the same amount of flagged ground, so the comparison does not depend on the cut-off.
        net, seen = np.load(CACHE / f"pred_{area}.npz")["prob"].astype("float32"), np.kron(~d["no_image"], np.ones((UP, UP), bool))
        def matched(other):
            return scores(clean((net > np.quantile(net[seen], 1 - other[seen].mean())) & seen, d), d)
        published = clean(published, d)
        result["areas"].append(dict(
            area=area, ap_trees=float(average_precision_score(truth[ok], prob[ok])),
            trees=scores(trees_flagged, d), network_same_ground_as_trees=matched(trees_flagged),
            worldcover=scores(published, d), network_same_ground_as_worldcover=matched(published)))
        r = result["areas"][-1]
        print(area, f"AP trees {r['ap_trees']:.2f}", *(f"| {k}: found {r[k]['ponds_found']:.2f} right {r[k]['spots_right']:.2f}"
              for k in ("trees", "network_same_ground_as_trees", "worldcover", "network_same_ground_as_worldcover")), flush=True)
    with open("baselines.json", "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
