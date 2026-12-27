"""Train the pond detector on the extra areas and test it on five areas it has never seen."""
import argparse
import json

import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.ndimage import label
from sklearn.metrics import average_precision_score

import network
from config import ALL_AREAS, AREAS, CACHE, CHECK, EXTRA, LAND, LAND_CHECK, bbox
from features import FINE, UP, load
from landcover import download_cover
from overture import fetch
from sentinel import download

SIZES = [(100, 300), (300, 600), (600, 1200), (1200, 20000)]  # pond area in m2
MIN_SPOT = 4  # smallest flagged spot kept, in 5 m pixels (100 m2)


def get_data():
    for area in ALL_AREAS:
        print(area, *download(area), flush=True)
    for area in LAND:
        download_cover(area)
    for theme, kind, name in (("base", "water", "water"), ("buildings", "building", "homes")):
        for area in ALL_AREAS if name == "water" else AREAS:
            pq.write_table(fetch(theme, kind, bbox(area), ["geometry", "sources"]), CACHE / f"{name}_{area}.parquet")


def usable(d):
    """5 m pixels where we know the answer: clearly water or clearly not, and seen by the satellite."""
    clear = (d["fine_share"] >= 0.5) | (d["fine_share"] <= 0.1)
    return clear & np.kron(~d["ignore"], np.ones((UP, UP), bool))


def clean(flagged, d):
    """Drop spots under 100 m2 and anything the satellite did not see."""
    flagged = flagged & np.kron(~d["no_image"], np.ones((UP, UP), bool))
    spots, _ = label(flagged)
    size = np.bincount(spots.ravel())
    size[0] = 0
    return size[spots] >= MIN_SPOT


def ponds_found(flagged, d):
    """A mapped pond counts as found when at least half of it is flagged."""
    ids = d["pond_id"]
    on_2m = np.kron(flagged, np.ones((FINE, FINE), bool)).reshape(ids.shape[0], UP, ids.shape[1], UP).mean((1, 3))
    size = np.bincount(ids.ravel())
    covered = np.bincount(ids.ravel(), on_2m.ravel()) / np.maximum(size, 1)
    m2 = size * (10 / FINE) ** 2
    m2[0] = 0
    return m2, covered >= 0.5


def spots_right(flagged, d):
    """Share of flagged spots that lie at least half on mapped water."""
    spots, n = label(flagged & np.kron(~d["ignore"], np.ones((UP, UP), bool)))
    size = np.bincount(spots.ravel(), minlength=n + 1)[1:]
    wet = np.bincount(spots.ravel(), d["fine_share"].ravel(), minlength=n + 1)[1:]
    return float((wet / size >= 0.5).mean()) if n else 0.0


def scores(flagged, d):
    ok, truth = usable(d), d["fine_share"] >= 0.5
    hit = (flagged & truth & ok).sum()
    m2, found = ponds_found(flagged, d)
    ponds = (m2 >= SIZES[0][0]) & (m2 < SIZES[-1][1])
    recall, precision = float(found[ponds].mean()), spots_right(flagged, d)
    by_size = {f"{lo}-{hi}": dict(ponds=int(s.sum()), found=int(found[s].sum()))
               for lo, hi in SIZES for s in [(m2 >= lo) & (m2 < hi)]}
    return dict(precision=float(hit / max((flagged & ok).sum(), 1)), recall=float(hit / (truth & ok).sum()),
                spots_right=precision, ponds_found=recall,
                pond_f1=2 * precision * recall / max(precision + recall, 1e-9), by_size=by_size)


def choose_cut(maps, data):
    """The cut-off with the best balance of ponds found and spots that are right, on the check areas."""
    cuts = np.array([0.02, 0.04, 0.06, 0.08, *np.arange(0.1, 0.9, 0.05)])
    f1 = [np.mean([scores(clean(maps[a] > t, data[a]), data[a])["pond_f1"] for a in maps]) for t in cuts]
    print("cut-offs", dict(zip(cuts.round(2).tolist(), np.round(f1, 3).tolist())))
    return float(cuts[int(np.argmax(f1))])


def false_alarms(net, cut, data):
    """Share of known dry ground that is flagged in the open-land areas kept back from training."""
    out = {}
    for a in LAND_CHECK:
        d = data[a]
        dry = (d["fine_weight"] > 0) & (d["fine_share"] == 0)
        out[a] = float(clean(network.predict(net, d) > cut, d)[dry].mean())
    return out


def evaluate(area, prob, d, cut):
    flagged = clean(prob > cut, d)
    np.savez_compressed(CACHE / f"pred_{area}.npz", prob=prob.astype("float16"), flagged=flagged)
    # Fair comparison: the simple water index may flag exactly as much ground as the model.
    ndwi = network.enlarge(d["ndwi"])
    seen = np.kron(~d["no_image"], np.ones((UP, UP), bool))
    simple = (ndwi > np.quantile(ndwi[seen], 1 - flagged[seen].mean())) & seen
    ok, truth = usable(d), d["fine_share"] >= 0.5
    return dict(area=area, flagged=float(flagged[seen].mean()),
                ap_model=float(average_precision_score(truth[ok], prob[ok])),
                ap_simple=float(average_precision_score(truth[ok], ndwi[ok])),
                model=scores(flagged, d), simple=scores(simple, d))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--download", action="store_true", help="fetch the public data first")
    ap.add_argument("--reuse", action="store_true", help="test the saved network without training again")
    ap.add_argument("--steps", type=int, default=1400)
    ap.add_argument("--seed", type=int, default=0, help="random start for training")
    args = ap.parse_args()
    if args.download:
        get_data()
    data = {a: load(a) for a in ALL_AREAS}
    if args.reuse:
        net = network.PondNet(len(data["Pekua"]["image"]))
        net.load_state_dict(torch.load(CACHE / "pondnet.pt", weights_only=True))
        net.eval()
    else:
        net = network.train([data[a] for a in EXTRA if a not in CHECK],
                            [data[a] for a in LAND if a not in LAND_CHECK], args.steps, args.seed)
        torch.save(net.state_dict(), CACHE / "pondnet.pt")
    cut = choose_cut({a: network.predict(net, data[a]) for a in CHECK}, data)
    results = [evaluate(a, network.predict(net, data[a]), data[a], cut) for a in AREAS]
    alarms = false_alarms(net, cut, data)
    with open("results.json", "w") as f:
        json.dump(dict(cut=cut, open_land_flagged=alarms, areas=results), f, indent=1)
    print(f"cut {cut:.2f}", alarms)
    for r in results:
        print(f"{r['area']:11} AP {r['ap_model']:.2f} vs {r['ap_simple']:.2f}", *(
            f"| {k}: P {r[k]['precision']:.2f} R {r[k]['recall']:.2f} spots {r[k]['spots_right']:.2f} ponds {r[k]['ponds_found']:.2f}"
            for k in ("model", "simple")))
    for k in ("model", "simple"):
        print(k, *(f"{s}: {sum(r[k]['by_size'][s]['found'] for r in results) / sum(r[k]['by_size'][s]['ponds'] for r in results):.0%}"
                   for s in results[0][k]["by_size"]))
