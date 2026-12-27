"""Test networks trained from different random starts, to see how much the results depend on chance.

python stability.py cache/a.pt cache/b.pt
"""
import json
import sys

import torch

import network
from config import AREAS, CHECK, LAND_CHECK
from features import load
from run import choose_cut, clean, false_alarms, scores


def test(path, data):
    net = network.PondNet(len(data["Pekua"]["image"]))
    net.load_state_dict(torch.load(path, weights_only=True))
    net.eval()
    cut = choose_cut({a: network.predict(net, data[a]) for a in CHECK}, data)
    by_area = {a: scores(clean(network.predict(net, data[a]) > cut, data[a]), data[a]) for a in AREAS}
    sizes = [s for r in by_area.values() for s in r["by_size"].values()]
    return dict(cut=cut, ponds_found=sum(s["found"] for s in sizes) / sum(s["ponds"] for s in sizes),
                by_area={a: dict(ponds_found=r["ponds_found"], spots_right=r["spots_right"]) for a, r in by_area.items()},
                open_land_flagged=false_alarms(net, cut, data))


if __name__ == "__main__":
    data = {a: load(a) for a in [*AREAS, *CHECK, *LAND_CHECK]}
    result = [test(path, data) for path in sys.argv[1:]]
    with open("stability.json", "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))
