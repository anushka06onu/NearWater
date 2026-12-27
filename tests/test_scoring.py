"""The rules for finding ponds, checked on a small made-up map."""
import numpy as np
import pytest

from features import FINE, UP
from run import clean, ponds_found, scores, spots_right


@pytest.fixture
def d():
    """20 x 20 satellite pixels with two ponds of 20 m x 20 m."""
    n = 20
    ids = np.zeros((n * FINE, n * FINE), "int32")
    ids[20:30, 20:30] = 1
    ids[60:70, 60:70] = 2
    share = np.kron(ids > 0, np.ones((UP, UP))).reshape(n * UP, FINE, n * UP, FINE).mean((1, 3))
    none = np.zeros((n, n), bool)
    return dict(pond_id=ids, fine_share=share, ignore=none, no_image=none)


def flag(*boxes):
    flagged = np.zeros((40, 40), bool)
    for r0, r1, c0, c1 in boxes:
        flagged[r0:r1, c0:c1] = True
    return flagged


def test_pond_needs_half_of_it_flagged(d):
    size, found = ponds_found(flag((8, 12, 8, 10), (24, 28, 24, 25)), d)
    assert size[1:].tolist() == [400, 400]
    assert found[1:].tolist() == [True, False]  # one half, and one quarter


def test_share_of_right_spots(d):
    assert spots_right(flag((8, 12, 8, 12), (0, 3, 0, 3)), d) == 0.5
    assert spots_right(flag(), d) == 0


def test_perfect_map(d):
    s = scores(d["fine_share"] >= 0.5, d)
    assert s["ponds_found"] == s["spots_right"] == s["precision"] == s["recall"] == 1
    assert s["by_size"]["300-600"] == dict(ponds=2, found=2)


def test_tiny_spots_and_missing_images_are_dropped(d):
    d["no_image"] = np.zeros((20, 20), bool)
    d["no_image"][:5] = True
    kept = clean(flag((0, 4, 0, 4), (20, 21, 0, 3), (30, 32, 0, 2)), d)
    assert np.argwhere(kept).tolist() == [[30, 0], [30, 1], [31, 0], [31, 1]]
