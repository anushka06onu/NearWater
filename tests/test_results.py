"""The published results must follow from the published files."""
import csv
import json
import re
import shutil
from itertools import product
from pathlib import Path

import pytest

import sharp_check
from config import ALL_AREAS, AREAS, CHECK, EXTRA, FRESH, LAND, LAND_CHECK, SHARP_AREAS, SIZE_DEG
from fresh_test import total


def test_no_test_area_overlaps_training():
    train = [v for k, v in (EXTRA | LAND).items() if k not in CHECK + LAND_CHECK]
    for (x, y), (a, b) in product((AREAS | SHARP_AREAS).values(), train):
        assert max(abs(x - a), abs(y - b)) > SIZE_DEG - 1e-9
    for (x, y), (a, b) in product(FRESH.values(), (ALL_AREAS | SHARP_AREAS).values()):
        assert max(abs(x - a), abs(y - b)) > SIZE_DEG - 1e-9


@pytest.mark.parametrize("name", ["first", "second", "third"])
def test_scores_follow_from_the_labels(name, tmp_path):
    for file in ("key.csv", "answers.csv"):
        shutil.copy(f"check/{name}/{file}", tmp_path)
    sharp_check.score(tmp_path)
    assert json.loads((tmp_path / "score.json").read_text()) == json.loads(Path(f"check/{name}/score.json").read_text())


def test_agreement_with_a_person(tmp_path):
    for file in ("key.csv", "answers.csv"):
        shutil.copy(f"check/third/{file}", tmp_path)
    rows = list(csv.DictReader(open("check/third/answers.csv")))
    for r in rows[:20]:  # a person who disagrees on 20 pictures
        r["answer"] = "not water" if r["answer"] == "pond" else "pond"
    with open(tmp_path / "person.csv", "w", newline="") as f:
        out = csv.DictWriter(f, ["picture", "answer"], extrasaction="ignore")
        out.writeheader()
        out.writerows(rows)
    sharp_check.agree(tmp_path, tmp_path / "person.csv")
    result = json.loads((tmp_path / "agreement.json").read_text())
    assert result["pictures"] == len(rows)
    assert result["same_label"] == pytest.approx(1 - 20 / len(rows), abs=0.001)
    assert result["kappa_pond"] < 1


def test_final_test_totals():
    fresh = json.loads(Path("fresh_test.json").read_text())
    assert [a["area"] for a in fresh["areas"]] == list(FRESH)
    for method in ("network", "ndwi", "trees", "network_same_ground_as_trees"):
        assert total(fresh["areas"], method) == pytest.approx(fresh["summary"][method]["ponds_found"])


def test_review_page_does_not_reveal_answers():
    text = Path("docs/data/review.js").read_text()
    pictures = json.loads(re.fullmatch(r"const PICTURES = (.*);\n", text, re.S)[1])
    with open("check/third/key.csv") as f:
        assert pictures == {k["picture"]: json.loads(k["outline"]) for k in csv.DictReader(f)}
