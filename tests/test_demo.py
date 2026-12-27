"""The network in the browser must give the same map as the network in Python."""
import base64
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from config import MODEL
from network import PondNet


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
@pytest.mark.parametrize("place", [2, 8])
def test_browser_matches_python(place):
    text = Path(f"docs/data/place{place}.js").read_text()
    data = json.loads(re.fullmatch(r"Demo\.place\(\d+, (.*)\);\n", text, re.S)[1])
    x = np.frombuffer(base64.b64decode(data["input"]), "int8").reshape(32, 112, 112).astype("float32") * 5 / 127
    net = PondNet(32)
    net.load_state_dict(torch.load(MODEL, weights_only=True))
    with torch.no_grad():
        expected = torch.sigmoid(net.eval()(torch.from_numpy(x)[None]))[0, 0].numpy()
    out = subprocess.run(["node", "tests/run_demo.js", str(place)], capture_output=True, check=True).stdout
    got = np.frombuffer(out, "float32").reshape(224, 224)
    assert expected.max() > 0.5  # the place holds water, so the comparison means something
    assert np.abs(got - expected).max() < 0.002
