"""The shipped model reproduces its evaluation on the sample tiles; the evidence map is sane; uploads are checked; every
page renders."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from lens.model import Classifier, open_image

PAGES = ["views/examine.py", "views/slidebox.py", "views/accuracy.py", "views/tissue.py", "views/method.py"]


@pytest.fixture(scope="module")
def clf():
    return Classifier()


def test_model_matches_saved_test_predictions(clf):
    preds = pd.read_csv("data/test_predictions.csv")
    preds["stem"] = preds["filename"].str.rsplit(".", n=1).str[0]
    preds = preds.set_index("stem")
    for s in clf.meta["samples"]:
        probs = clf.probabilities(Image.open(f"samples/{s['file']}"))
        top, p = next(iter(probs.items()))
        row = preds.loc[s["file"].removesuffix(".jpg")]
        assert top == row["pred"], s["file"]
        assert abs(p - row["confidence"]) < 0.01, s["file"]


def test_samples_come_from_distinct_test_photos(clf):
    s = pd.DataFrame(clf.meta["samples"])
    test_photos = set(pd.read_csv("data/test_predictions.csv")["photo"])
    assert s["photo"].is_unique and set(s["photo"]) <= test_photos


def test_probabilities_sum_to_one_and_cover_every_class(clf):
    probs = clf.probabilities(Image.new("RGB", (300, 200), (200, 120, 170)))
    assert set(probs) == set(clf.classes) and abs(sum(probs.values()) - 1) < 1e-4


def test_evidence_map_shape_and_range(clf):
    image = Image.open(f"samples/{clf.meta['samples'][0]['file']}")
    probs, maps = clf.read(image)
    h = clf.heat(maps, next(iter(probs)))
    assert h.shape == maps.shape[1:] and 0 <= h.min() and h.max() <= 1
    out = clf.overlay(image, maps, next(iter(probs)), size=128)
    assert out.size == (128, 128) and np.asarray(out).std() > 0


def test_uploads_are_checked():
    with pytest.raises(ValueError):
        open_image(b"not an image")
    small = io.BytesIO()
    Image.new("RGB", (40, 40)).save(small, format="PNG")
    with pytest.raises(ValueError):
        open_image(small.getvalue())


def run(module: str) -> AppTest:
    script = f"""
import importlib
from slide.ui import inject_css
inject_css()
importlib.import_module("{module.replace('/', '.').removesuffix('.py')}").render()
"""
    return AppTest.from_string(script, default_timeout=90).run()


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = run(page)
    assert not at.exception, at.exception


def test_examine_class_map_and_upload_mode():
    at = run("views/examine.py")
    at.selectbox(key="e_class").set_value("Squamous cell carcinoma").run()
    assert not at.exception
    at.toggle(key="e_cam").set_value(False).run()
    assert not at.exception
    at.segmented_control(key="e_src").set_value("Upload").run()
    assert not at.exception and at.info


def test_slide_box_filters():
    at = run("views/slidebox.py")
    for choice in ["Adenocarcinoma", "Wrong only"]:
        at.segmented_control(key="b_show").set_value(choice).run()
        assert not at.exception
