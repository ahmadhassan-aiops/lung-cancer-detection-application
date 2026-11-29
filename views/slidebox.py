"""LC-02 Slide box: test tiles laid out in a slide box, each with the class the model read."""

from __future__ import annotations

import streamlit as st

from slide import data, ui


def render() -> None:
    m = data.meta()
    s = data.samples()
    per = len(s) // len(m["classes"])
    ui.page("LC-02", "Slide box", "A box of test tiles",
            f"{len(s)} test tiles, {per} per class, each from a different original photo; none of those photos was used in "
            "training. Each tile shows the class the model read; a red edge marks a wrong reading.")
    show = st.segmented_control("Show", ["All", *[ui.short(c) for c in m["classes"]], "Wrong only"], default="All", key="b_show")
    view = s
    if show == "Wrong only":
        view = s[~s["right"]]
    elif show and show != "All":
        view = s[s["label"].map(ui.short) == show]
    with ui.panel("01", "The slide box", "grid_view", "Hover a tile for its label and the confidence.", main=True):
        cells = ""
        for r in view.itertuples():
            cells += (f'<div class="cell{"" if r.right else " x"}" title="Labelled: {ui.esc(r.label)} | read: {ui.esc(r.pred)} '
                      f'({r.confidence:.0%})"><img src="{data.data_uri(data.sample_image(r.file), 180)}" alt="{ui.esc(r.label)}">'
                      f'<span class="tag" style="--c:{ui.colour(r.pred)}">{ui.esc(ui.short(r.pred))} {r.confidence:.0%}</span></div>')
        st.html(f'<div class="box">{cells}</div>' if cells else '<p class="sub">No tiles to show.</p>')
        wrong = s[~s["right"]]
        ui.takeaway(f"{int(s['right'].sum())} of {len(s)} read correctly in this box. "
                    + ("Wrong readings: " + "; ".join(f"{ui.esc(r.label)} read as {ui.esc(r.pred)}" for r in wrong.itertuples())
                       if len(wrong) else "No wrong readings in this box; the Accuracy page has the full test set."))
    ui.footer()
