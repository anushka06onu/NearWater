"""Train on four areas, test on the fifth, and repeat for every area."""
import argparse
import json

import numpy as np
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from config import AREAS, CACHE, bbox
from features import FINE, NDWI, load
from overture import fetch
from sentinel import download

SIZES = [(100, 300), (300, 600), (600, 1200), (1200, 20000)]  # pond area in m2


def get_data():
    for area in AREAS:
        print(area, download(area), flush=True)
    for theme, kind, name in (("base", "water", "water"), ("buildings", "building", "homes")):
        for area in AREAS:
            pq.write_table(fetch(theme, kind, bbox(area), ["geometry", "sources"]), CACHE / f"{name}_{area}.parquet")


def usable(d):
    return ~d["ignore"] & ((d["share"] >= 0.5) | (d["share"] <= 0.1))


def sample(areas, rng, n=45000):
    xs, ys = [], []
    for d in areas:
        i = rng.choice(np.flatnonzero(usable(d)), n, replace=False)
        xs.append(d["x"].reshape(len(d["x"]), -1)[:, i].T)
        ys.append(d["share"].ravel()[i] >= 0.5)
    return np.concatenate(xs), np.concatenate(ys)


def scores(pred, truth):
    hit = (pred & truth).sum()
    p, r = hit / max(pred.sum(), 1), hit / truth.sum()
    return dict(precision=float(p), recall=float(r), f1=float(2 * p * r / max(p + r, 1e-9)))


def ponds_found(pred, pond_id):
    """Share of mapped ponds with at least half their area flagged, by pond size."""
    fine = np.kron(pred, np.ones((FINE, FINE), bool)).ravel()
    size = np.bincount(pond_id.ravel())
    covered = np.bincount(pond_id.ravel(), fine) / np.maximum(size, 1)
    m2 = size * (10 / FINE) ** 2
    m2[0] = 0
    out = {}
    for lo, hi in SIZES:
        s = (m2 >= lo) & (m2 < hi)
        out[f"{lo}-{hi}"] = dict(ponds=int(s.sum()), found=float((covered[s] >= 0.5).mean()))
    return out


def model():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, l2_regularization=1, random_state=0)


def evaluate(test, data):
    rng = np.random.default_rng(0)
    train = [a for a in AREAS if a != test]
    # The cut-off is chosen by holding out each training area in turn, never on the test area.
    cuts = np.arange(0.02, 0.9, 0.02)
    f1 = np.zeros(len(cuts))
    for held in train:
        x, y = sample([data[a] for a in train if a != held], rng)
        xv, yv = sample([data[held]], rng)
        pv = model().fit(x, y).predict_proba(xv)[:, 1]
        f1 += [scores(pv > t, yv)["f1"] for t in cuts]
    cut = cuts[f1.argmax()]

    x, y = sample([data[a] for a in train], rng)
    d = data[test]
    prob = model().fit(x, y).predict_proba(d["x"].reshape(len(d["x"]), -1).T)[:, 1].reshape(d["share"].shape)
    ok, truth = usable(d), d["share"] >= 0.5
    pred = prob > cut
    # Fair comparison: the simple water index may flag exactly as many pixels as the model.
    ndwi = d["x"][NDWI]
    simple = ndwi > np.quantile(ndwi, 1 - pred.mean())
    np.savez_compressed(CACHE / f"pred_{test}.npz", prob=prob.astype("float32"), cut=cut)
    return dict(area=test, cut=float(cut), flagged=float(pred.mean()), mapped_water=float(truth[ok].mean()),
                ap_model=float(average_precision_score(truth[ok], prob[ok])),
                ap_simple=float(average_precision_score(truth[ok], ndwi[ok])),
                model=scores(pred[ok], truth[ok]) | dict(found=ponds_found(pred, d["pond_id"])),
                simple=scores(simple[ok], truth[ok]) | dict(found=ponds_found(simple, d["pond_id"])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--download", action="store_true", help="fetch the public data first")
    if ap.parse_args().download:
        get_data()
    data = {a: load(a) for a in AREAS}
    results = [evaluate(a, data) for a in AREAS]
    with open("results.json", "w") as f:
        json.dump(results, f, indent=1)
    for r in results:
        print(f"{r['area']}: cut {r['cut']:.2f}, flagged {r['flagged']:.1%}, AP {r['ap_model']:.2f} vs {r['ap_simple']:.2f}")
        for k in ("model", "simple"):
            m = r[k]
            print(f"{r['area']:11}{k:7} P {m['precision']:.2f} R {m['recall']:.2f} F1 {m['f1']:.2f} found",
                  *(f"{s}:{v['found']:.0%}/{v['ponds']}" for s, v in m["found"].items()))
    for k in ("model", "simple"):
        print(k, "all areas:", *(f"{lo}-{hi}: {sum(r[k]['found'][f'{lo}-{hi}']['found'] * r[k]['found'][f'{lo}-{hi}']['ponds'] for r in results) / sum(r[k]['found'][f'{lo}-{hi}']['ponds'] for r in results):.0%}" for lo, hi in SIZES))
