"""Page registry (slide-label row, native navigation hidden)."""

import streamlit as st

from views import accuracy, examine, method, slidebox, tissue

EXAMINE = st.Page(examine.render, title="Examine", icon=":material/biotech:", url_path="examine", default=True)
BOX = st.Page(slidebox.render, title="Slides", icon=":material/grid_view:", url_path="slide-box")
ACCURACY = st.Page(accuracy.render, title="Accuracy", icon=":material/leaderboard:", url_path="accuracy")
TISSUE = st.Page(tissue.render, title="Tissue", icon=":material/menu_book:", url_path="tissue")
METHOD = st.Page(method.render, title="Method", icon=":material/description:", url_path="method")

PAGES = [EXAMINE, BOX, ACCURACY, TISSUE, METHOD]
