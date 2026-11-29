"""
Lung Cancer Detection: reads a lung tissue image (H&E-stained microscope tile) as benign tissue, adenocarcinoma or squamous cell
carcinoma, shows how sure it is and where in the tile the evidence sits. A fine-tuned ImageNet model exported to ONNX
and run on CPU; trained by train.py, inference code in lens/. For learning and demonstration only, not for diagnosis.
"""

import streamlit as st

st.set_page_config(page_title="Lung Cancer Detection | Lung tissue images | Ahmad Hassan", page_icon=":material/biotech:",
                   layout="wide", initial_sidebar_state="collapsed")

from nav import PAGES  # noqa: E402
from slide.ui import icon, inject_css  # noqa: E402

inject_css()
current = st.navigation(PAGES, position="hidden")
cols = st.columns([2.5, 1, 1, 1, 1, 1], vertical_alignment="center")
cols[0].html(f'<div class="brand"><span class="mk">{icon("biotech")}</span><div><p class="name">Lung Cancer Detection</p>'
             '<p class="tagline">From H&amp;E tissue images</p></div></div>')
for col, p in zip(cols[1:], PAGES):
    col.page_link(p, label=p.title, icon=p.icon, width="stretch")
k = [p.title for p in PAGES].index(current.title) + 2
st.html(f'<style>[data-testid="stHorizontalBlock"]:has(.brand) > [data-testid="stColumn"]:nth-child({k}) a '
        '{ background: #3b2c74 !important; border-color: #3b2c74 !important; border-left-color: #b02f68 !important; } '
        f'[data-testid="stHorizontalBlock"]:has(.brand) > [data-testid="stColumn"]:nth-child({k}) a p, '
        f'[data-testid="stHorizontalBlock"]:has(.brand) > [data-testid="stColumn"]:nth-child({k}) a span '
        '{ color: #fff !important; }</style>')
current.run()
