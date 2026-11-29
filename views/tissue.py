"""LC-04 Tissue: the three classes, what each looks like under the microscope, with test tiles and their recall."""

from __future__ import annotations

import streamlit as st

from slide import data, ui

ABOUT = {
    "Benign tissue": "Normal lung: thin-walled air sacs (alveoli) lined by flat cells, open white spaces between them, and "
                     "small vessels. The open, lacy pattern is the main sign.",
    "Adenocarcinoma": "The most common lung cancer, starting in mucus-making gland cells. Tumour cells tend to form glands, "
                      "tubes or papillary fronds, sometimes with mucin; nuclei are enlarged and crowded.",
    "Squamous cell carcinoma": "A cancer of the flat cells lining the airways. Tumour cells grow in solid sheets and nests; "
                               "keratin (pink, sometimes in whorled 'pearls') and bridges between cells are typical.",
}


def render() -> None:
    m = data.meta()
    s = data.samples()
    t, cm, classes = m["test"], m["confusion"], m["classes"]
    ui.page("LC-04", "Tissue", "The three classes",
            "What each class looks like on an H&amp;E slide (haematoxylin stains nuclei purple, eosin stains cytoplasm and "
            "fibres pink), with test tiles and how often the model reads each class correctly.")
    for k, name in enumerate(classes):
        i = classes.index(name)
        wrong = sorted(((n, classes[j]) for j, n in enumerate(cm[i]) if j != i and n), reverse=True)
        conf = (f"Most often confused with {ui.esc(wrong[0][1])} ({wrong[0][0]} of {sum(cm[i]):,} test tiles)."
                if wrong else "No confusions on the test tiles.")
        with ui.panel(f"0{k + 1}", name, ui.TISSUE[name][1], main=k == 0):
            left, right = st.columns([1, 1.6], gap="medium")
            left.html(f'<p style="margin:0 0 .6rem">{ui.tissue(name)}</p><p style="line-height:1.6;margin:0 0 .7rem">'
                      f'{ABOUT[name]}</p><p class="sub" style="margin:0">{m["counts"]["per_class_images"][name]:,} tiles from '
                      f'{m["counts"]["per_class_photos"][name]} photos · test recall {t["recall"][name]:.1%}. {conf}</p>')
            files = list(s.loc[s["label"] == name, "file"])[:4]
            cols = right.columns(len(files))
            for col, f in zip(cols, files):
                col.html(f'<div class="tilev"><img src="{data.data_uri(data.sample_image(f), 220)}" alt="{ui.esc(name)} tile"></div>')
    ui.caution("These descriptions are general textbook features for orientation, not diagnostic criteria. Diagnosis needs a "
               "pathologist, the whole slide and often special stains.", "info")
    ui.footer()
