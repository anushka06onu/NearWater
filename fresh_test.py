"""Final test of the finished network on ten places that were never used before.

python fresh_test.py --download   # fetch the data first
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.metrics import average_precision_score

import network
from baselines import fit_trees
from config import CACHE, FRESH, bbox
from features import UP, load
from overture import fetch
from run import clean, scores, usable
from sentinel import download


def get_data():
    for area in FRESH:
        if not (CACHE / f"{area}.npz").exists():
            download(area)

    def water(area):
        pq.write_table(fetch("base", "water", bbox(area), ["geometry", "sources"]), CACHE / f"water_{area}.parquet")

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(water, FRESH))


def total(rows, method):
    sizes = [s for r in rows for s in r[method]["by_size"].values()]
    return sum(s["found"] for s in sizes) / sum(s["ponds"] for s in sizes)


def main():
    with open("results.json") as f:
        cut = json.load(f)["cut"]
    with open("baselines.json") as f:
        trees_cut = json.load(f)["trees_cut"]
    trees, rows = fit_trees(), []
    for area in FRESH:
        d = load(area)
        net = network.PondNet(len(d["image"]))
        net.load_state_dict(torch.load(CACHE / "pondnet.pt", weights_only=True))
        maps = dict(network=network.predict(net.eval(), d), trees=trees(d), ndwi=network.enlarge(d["ndwi"]))
        seen = np.kron(~d["no_image"], np.ones((UP, UP), bool))
        flagged = clean(maps["network"] > cut, d)
        trees_flagged = clean(maps["trees"] > trees_cut, d)

        def matched(name, other):
            """Another method at the same amount of flagged ground."""
            m = maps[name]
            return clean((m > np.quantile(m[seen], 1 - other[seen].mean())) & seen, d)

        ok, truth = usable(d), d["fine_share"] >= 0.5
        rows.append(dict(
            area=area, flagged=float(flagged[seen].mean()),
            ap={k: float(average_precision_score(truth[ok], m[ok])) for k, m in maps.items()},
            network=scores(flagged, d), ndwi=scores(matched("ndwi", flagged), d), trees=scores(trees_flagged, d),
            network_same_ground_as_trees=scores(matched("network", trees_flagged), d)))
        r = rows[-1]
        print(area, f"flagged {r['flagged']:.3f}", {k: round(v, 2) for k, v in r["ap"].items()}, *(
            f"| {k}: found {r[k]['ponds_found']:.2f} right {r[k]['spots_right']:.2f}"
            for k in ("network", "ndwi", "trees", "network_same_ground_as_trees")), flush=True)
    # Areas differ a lot, so the uncertainty comes from drawing whole areas again, not single ponds.
    rng = np.random.default_rng(0)
    draws = [[rows[i] for i in rng.integers(len(rows), size=len(rows))] for _ in range(5000)]
    summary = {}
    for k in ("network", "ndwi", "trees", "network_same_ground_as_trees"):
        summary[k] = dict(ponds_found=total(rows, k), interval=np.percentile([total(s, k) for s in draws], (2.5, 97.5)).tolist())
    gain = [total(s, "network_same_ground_as_trees") - total(s, "trees") for s in draws]
    summary["gain_over_trees_same_ground"] = dict(interval=np.percentile(gain, (2.5, 97.5)).tolist())
    with open("fresh_test.json", "w") as f:
        json.dump(dict(summary=summary, areas=rows), f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    if "--download" in sys.argv:
        get_data()
    main()
