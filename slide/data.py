"""Cached loaders: the classifier, its evaluation and the sample tiles."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from lens.model import Classifier

ROOT = Path(__file__).resolve().parents[1]


@st.cache_resource
def classifier() -> Classifier:
    return Classifier()


def meta() -> dict:
    return classifier().meta


@st.cache_data
def predictions() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "test_predictions.csv")
    df["right"] = df["label"] == df["pred"]
    return df


@st.cache_data
def samples() -> pd.DataFrame:
    s = pd.DataFrame(meta()["samples"])
    s["stem"] = s["file"].str.replace(".jpg", "", regex=False)
    p = predictions().assign(stem=lambda d: d["filename"].str.rsplit(".", n=1).str[0])
    s = s.merge(p[["stem", "pred", "confidence", "right"]], on="stem", how="left")
    # Within each class: correct readings first, the clearest first; the doubtful and wrong ones last
    order = {c: i for i, c in enumerate(meta()["classes"])}
    return s.assign(o=s["label"].map(order)).sort_values(["o", "right", "confidence"], ascending=[True, False, False]).drop(columns="o").reset_index(drop=True)


def sample_image(file: str) -> Image.Image:
    return Image.open(ROOT / "samples" / file)


def data_uri(image: Image.Image, size: int = 256) -> str:
    image = image.convert("RGB")
    image.thumbnail((size, size))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
