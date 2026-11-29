"""LC-01 Examine: one tissue tile, the class the model reads, how sure it is, and where in the tile the evidence sits."""

from __future__ import annotations

import streamlit as st

from lens.model import open_image
from slide import data, ui


def render() -> None:
    m = data.meta()
    clf = data.classifier()
    t, c = m["test"], m["counts"]
    ui.page("LC-01", "Examine", "What does this lung tissue show?",
            "Pick a test tile or upload your own H&amp;E-stained lung tissue image. A fine-tuned <b>EfficientNet-B0</b> reads it "
            "as <b>benign tissue, adenocarcinoma or squamous cell carcinoma</b>, shows how sure it is and highlights the "
            f"regions that drove the answer. On {c['test_images']:,} test tiles from {c['test_photos']} photos it never saw "
            f"in training, it read {t['accuracy']:.1%} correctly.")
    src = st.segmented_control("Tile from", ["Test slides", "Upload"], default="Test slides", key="e_src")
    image, label = None, None
    if src == "Upload":
        up = st.file_uploader("Lung tissue image (JPG or PNG, H&E stain)", type=["jpg", "jpeg", "png", "webp", "tif", "tiff"], key="e_up")
        ui.caution("The model learned from square H&amp;E tiles of lung tissue at one magnification from one dataset. Other "
                   "stains, organs, magnifications or scanners will be read less reliably, and any image is given one of the "
                   "three classes. Not for diagnosis.", "biotech")
        if up is not None:
            try:
                image = open_image(up.getvalue())
            except ValueError as err:
                st.error(str(err), icon=":material/broken_image:")
    else:
        s = data.samples()
        cls = st.selectbox("Class in the slide box", m["classes"], key="e_class")
        files = list(s.loc[s["label"] == cls, "file"])
        pick = st.radio("Tile", list(range(len(files))), horizontal=True, key="e_pick", format_func=lambda i: f"#{i + 1}")
        image, label = data.sample_image(files[pick or 0]), cls
    if image is None:
        st.info("Upload an image to examine it.", icon=":material/upload:")
        ui.footer()
        return

    probs, maps = clf.read(image)
    top, p = next(iter(probs.items()))
    left, right = st.columns([1.1, 1], gap="medium")
    with left, ui.panel("01", "The tile", "biotech", "Turn on the map to see where the evidence for a class sits."):
        show = st.toggle("Show where the evidence is", value=True, key="e_cam")
        target = st.selectbox("Evidence for", list(probs), key="e_target", disabled=not show) if show else top
        shown = clf.overlay(image, maps, target) if show else clf.square(image).resize((448, 448))
        st.html(f'<div class="tilev"><img src="{data.data_uri(shown, 448)}" alt="lung tissue tile"></div>'
                + ('<div class="ramp"><span>weaker</span><i></i><span>stronger</span></div>' if show else ""))
        if label:
            ok = label == top
            st.html(f'<p class="sub" style="margin:.7rem 0 0">Test tile (its original photo was never used in training). '
                    f'Labelled {ui.tissue(label)} <b style="color:{"#1f6f64" if ok else "#b3373c"}">'
                    f'{"read correctly" if ok else "read wrongly"}</b></p>')
    with right:
        with ui.panel("02", "The reading", "lab_research", main=True):
            band = "sure" if p >= .95 else "fairly sure" if p >= .8 else "unsure: needs a closer look"
            st.html(f'<p style="margin:0">{ui.verdict(top)}</p><p class="reading">'
                    f'{"Cancer" if ui.is_cancer(top) else "No cancer"} in this tile</p>'
                    f'<p class="sub" style="margin:0 0 .9rem">{p:.0%} confidence, {band}.</p>')
            rows = "".join(f'<span>{ui.tissue(k)}</span><span class="bar"><i style="width:{q * 100:.1f}%;--c:{ui.colour(k)}">'
                           f'</i></span><span class="v">{q:.0%}</span>' for k, q in probs.items())
            st.html(f'<div class="guess">{rows}</div>')
            second, q2 = list(probs.items())[1]
            if q2 >= .1:
                flip = ui.is_cancer(second) != ui.is_cancer(top)
                ui.caution(f"Also possible: <b>{ui.esc(second)}</b> ({q2:.0%})."
                           + (" That would change cancer or no cancer, so this tile needs a closer look." if flip else ""), "visibility")
        with ui.panel("03", "Reading the map", "travel_explore"):
            ui.notes("The map is a class activation map: the network's last feature maps weighted by the class's own "
                     "weights. Yellow marks where the evidence for the chosen class is strongest.",
                     "It shows what the model used, not a pathologist's outline. A plausible map (cell nests, glands, "
                     "keratin) adds trust; a map on empty space or the tile edge is a warning sign.")
    ui.footer()
