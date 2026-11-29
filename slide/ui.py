"""Lung Cancer Detection components: a pathology slide tray. Navigation is a row of slide labels; every block is a glass slide with a
frosted label end; tissue classes carry the stain colours of the lab (haematoxylin purple, eosin pink)."""

from __future__ import annotations

import html
from contextlib import contextmanager

import streamlit as st

from slide._controls import CONTROLS

CODE_URL = "https://github.com/ahmadhassan-aiops/lung-cancer-detection-application"
NOTEBOOK_URL = ("https://github.com/ahmadhassan-aiops/AIOPS-Portfolio-Projects/blob/main/4.%20Computer%20Vision%20Projects/"
                "Lung%20Cancer%20Detection/Lung_Cancer_Detection.ipynb")
LEARN_URL = "https://learn.ahmadhassanrx.com"
CREDIT = ("Images: the lung part of LC25000 (Borkowski et al., 2019, arXiv:1912.12142), 15,000 H&E-stained tiles made from "
          "750 original photos, grouped by original photo with LC25000-clean (github.com/GeorgeBatch/LC25000-clean). Model: ImageNet weights from "
          "torchvision, fine-tuned. For learning and demonstration only, not for diagnosis.")

# Tissue classes: colour, Material icon, short name
TISSUE = {
    "Benign tissue": ("#1f6f64", "spa", "Benign"),
    "Adenocarcinoma": ("#b02f68", "bubble_chart", "Adenocarcinoma"),
    "Squamous cell carcinoma": ("#8a4a0c", "layers", "Squamous"),
}
SOFT = {"Benign tissue": "#e6f3f0", "Adenocarcinoma": "#fbe9f1", "Squamous cell carcinoma": "#f8eedf"}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Young+Serif&family=Karla:wght@400;500;700;800&family=Fira+Code:wght@400;500;600&display=swap');
:root { --paper:#f4f2f7; --glass:#ffffff; --ink:#1e1b2b; --muted:#575268; --faint:#6d6880; --line:#d9d4e4;
        --hema:#3b2c74; --hema-soft:#ece8f6; --eosin:#b02f68; --eosin-soft:#fbe9f1; }
html, body, [data-testid="stAppViewContainer"] { font-family: 'Karla', 'Segoe UI', sans-serif; color: var(--ink); }
[data-testid="stAppViewContainer"], [data-testid="stMain"] { background: var(--paper); }
.block-container { padding-top: 4.2rem; max-width: 1240px; }
header[data-testid="stHeader"] { background: var(--paper); }
.msr { font-family: 'Material Symbols Rounded'; font-weight: normal; font-style: normal; line-height: 1; display: inline-block;
       -webkit-font-feature-settings: 'liga'; font-feature-settings: 'liga'; -webkit-font-smoothing: antialiased; }

/* Every block is a glass slide: a frosted label end on the left */
[data-testid="stVerticalBlock"][data-test-scroll-behavior] { border: 1px solid var(--line) !important; border-radius: 6px !important;
    background: var(--glass); box-shadow: 0 1px 2px rgba(30, 27, 43, .06), 0 8px 20px -14px rgba(59, 44, 116, .35);
    padding: 1.05rem 1.25rem 1.1rem 2.2rem !important; position: relative; }
[data-testid="stVerticalBlock"][data-test-scroll-behavior]::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 1.15rem;
    border-radius: 6px 0 0 6px; border-right: 1px solid var(--line);
    background: repeating-linear-gradient(135deg, #f1eff5 0 3px, #e4e0ec 3px 5px); }
[data-testid="stVerticalBlock"][data-test-scroll-behavior][class*="st-key-main_"]::before {
    background: repeating-linear-gradient(135deg, #5b4c97 0 3px, var(--hema) 3px 5px); border-right-color: var(--hema); }
[data-testid="stVerticalBlock"][data-test-scroll-behavior][class*="st-key-main_"] { border-color: #b9b0d6 !important; }

/* Navigation: slide labels */
[data-testid="stHorizontalBlock"]:has(.brand) { gap: .45rem; align-items: center; margin-bottom: .3rem; padding-bottom: .8rem;
    border-bottom: 2px solid var(--hema); }
.brand { display: flex; align-items: center; gap: .65rem; }
.brand .mk { width: 2.7rem; height: 2.7rem; border-radius: 50%; background: var(--hema);
             color: #fff; display: grid; place-items: center; box-shadow: 0 0 0 3px #fff, 0 0 0 4px var(--line); }
.brand .mk .msr { font-size: 1.35rem; }
.brand .name { font-family: 'Young Serif', Georgia, serif; font-size: 1.4rem; margin: 0; line-height: 1; }
.brand .tagline { font-family: 'Fira Code', monospace; font-size: .7rem; letter-spacing: .06em; color: var(--muted); margin: .25rem 0 0; text-transform: uppercase; }
[data-testid="stHorizontalBlock"]:has(.brand) [data-testid="stPageLink"] a { justify-content: center; background: #fff; border: 1px solid var(--line);
    border-left: 10px solid #e4e0ec; border-radius: 4px; padding: .45rem .5rem; }
[data-testid="stHorizontalBlock"]:has(.brand) [data-testid="stPageLink"] a p { font-family: 'Fira Code', monospace; font-weight: 600; font-size: .86rem;
    letter-spacing: .03em; color: var(--ink); white-space: nowrap; }
[data-testid="stHorizontalBlock"]:has(.brand) [data-testid="stPageLink"] a span { color: var(--hema); }
[data-testid="stHorizontalBlock"]:has(.brand) [data-testid="stPageLink"] a:hover { border-color: var(--hema); }
[data-testid="stHorizontalBlock"]:has(.brand) [data-testid="stPageLink"] a:focus-visible { outline: 2px solid var(--hema) !important; outline-offset: 2px; }

@media (max-width: 1100px) {
  [data-testid="stHorizontalBlock"]:has(.brand) [data-testid="stPageLink"] a { padding: .45rem .2rem; border-left-width: 5px; }
  [data-testid="stHorizontalBlock"]:has(.brand) [data-testid="stPageLink"] a p { font-size: .72rem; letter-spacing: 0; }
  .brand .name { font-size: 1.15rem !important; } }
.kicker { font-family: 'Fira Code', monospace; font-size: .76rem; color: var(--muted); margin: 1.3rem 0 .4rem; letter-spacing: .06em; text-transform: uppercase; }
.kicker b { color: var(--eosin); font-weight: 600; }
.title { font-family: 'Young Serif', Georgia, serif; font-size: 2.45rem; font-weight: 400; margin: 0; line-height: 1.12; }
.lead { color: var(--muted); font-size: 1.06rem; line-height: 1.6; max-width: 840px; margin: .55rem 0 1.15rem; }
.lead b { color: var(--ink); }

/* Slide title: the label written on the frosted end */
.lbl { display: flex; align-items: baseline; gap: .65rem; margin: 0 0 .7rem; padding-bottom: .55rem; border-bottom: 1px dashed var(--line); }
.lbl .no { font-family: 'Fira Code', monospace; font-size: .72rem; font-weight: 600; color: #fff; background: var(--hema); border-radius: 3px; padding: .08rem .4rem; }
.lbl .t { font-family: 'Young Serif', Georgia, serif; font-size: 1.22rem; margin: 0; line-height: 1.25; }
.lbl .ic { margin-left: auto; color: var(--faint); align-self: center; }
.lbl .ic .msr { font-size: 1.3rem; }
.sub { font-size: .93rem; color: var(--muted); margin: -.15rem 0 .85rem; line-height: 1.5; }

.tiles { display: grid; grid-template-columns: repeat(var(--n), minmax(0, 1fr)); gap: .6rem; margin: 0 0 1rem; }
@media (max-width: 860px) { .tiles { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.tile { background: #fff; border: 1px solid var(--line); border-radius: 6px; padding: .6rem .85rem .65rem; border-top: 4px solid #e4e0ec; }
.tile.hl { border-top-color: var(--eosin); }
.tile-l { font-family: 'Fira Code', monospace; font-size: .7rem; letter-spacing: .04em; text-transform: uppercase; color: var(--muted); margin: 0; }
.tile-v { font-family: 'Young Serif', Georgia, serif; font-size: 1.9rem; margin: .15rem 0; line-height: 1.1; }
.tile-n { font-size: .82rem; color: var(--faint); margin: 0; line-height: 1.4; }

/* Reading: the class tag, the probability bars */
.verdict { display: inline-flex; align-items: center; gap: .45rem; color: #fff; background: var(--c); border-radius: 4px; padding: .4rem .95rem .4rem .7rem;
           font-weight: 800; font-size: 1.05rem; }
.verdict .msr { font-size: 1.3rem; }
.tx { display: inline-flex; align-items: center; gap: .3rem; font-weight: 700; font-size: .86rem; border: 1px solid var(--c); color: var(--c);
      background: var(--s); border-radius: 4px; padding: .06rem .5rem .06rem .4rem; white-space: nowrap; }
.tx .msr { font-size: .95rem; }
.guess { display: grid; grid-template-columns: max-content 1fr 3.4rem; gap: .45rem .6rem; align-items: center; font-size: .92rem; }
.guess .bar { height: 12px; background: #eeebf3; border-radius: 2px; overflow: hidden; }
.guess .bar i { display: block; height: 100%; background: var(--c); }
.guess .v { font-family: 'Fira Code', monospace; font-weight: 600; text-align: right; }
.reading { font-family: 'Young Serif', Georgia, serif; font-size: 1.75rem; margin: .5rem 0 .15rem; line-height: 1.2; }
.tilev img { width: 100%; max-width: 420px; display: block; margin: 0 auto; border-radius: 4px; border: 1px solid var(--line); }
.ramp { display: flex; align-items: center; gap: .5rem; font-size: .8rem; color: var(--muted); margin: .55rem auto 0; max-width: 420px; }
.ramp i { flex: 1; height: 8px; border-radius: 2px; background: linear-gradient(90deg, rgba(12,110,105,.15), #0c6e69, #ffd640); }

/* Slide box: tiles in rows */
.box { display: grid; grid-template-columns: repeat(auto-fill, minmax(118px, 1fr)); gap: 10px; background: #2b2540; padding: 10px; border-radius: 6px; }
.cell { background: #fff; border-radius: 3px; padding: 4px 4px 0; position: relative; }
.cell img { width: 100%; display: block; border-radius: 2px; }
.cell .tag { display: block; font-family: 'Fira Code', monospace; font-size: .64rem; font-weight: 600; color: var(--c); padding: .2rem .1rem .25rem;
             white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.cell.x { box-shadow: 0 0 0 3px #e0565b; }

.tbl { width: 100%; border-collapse: separate; border-spacing: 0; font-size: .9rem; border: 1px solid var(--line); border-radius: 6px; overflow: hidden; }
.tbl th { font-family: 'Fira Code', monospace; font-size: .7rem; font-weight: 600; letter-spacing: .04em; text-transform: uppercase; color: #fff;
          text-align: left; padding: .5rem .6rem; background: var(--hema); }
.tbl td { padding: .45rem .6rem; border-top: 1px solid #eeebf3; vertical-align: top; }
.tbl td:first-child { white-space: nowrap; }
.tbl th.n, .tbl td.n { text-align: right; }
.tbl td.n { font-family: 'Fira Code', monospace; font-weight: 500; font-variant-numeric: tabular-nums; }
.tbl tbody tr:nth-child(even) td { background: #faf9fc; }
.tbl tbody tr.pick td { background: var(--hema-soft); font-weight: 800; }
.tbl tbody tr.base td { color: var(--muted); font-style: italic; }
.mx td.v { text-align: center; font-family: 'Fira Code', monospace; font-weight: 600; padding: .5rem .3rem; }
.mx td.v.d { background: var(--hema-soft) !important; color: var(--hema); }
.mx td.v.e { background: var(--eosin-soft) !important; color: var(--eosin); }
.mx th.c { text-align: center; }

.notes { margin: .9rem 0 0; border-left: 3px solid var(--eosin); background: #fdf8fb; padding: .55rem .9rem .45rem; border-radius: 0 6px 6px 0; }
.notes .h { font-family: 'Fira Code', monospace; font-size: .72rem; letter-spacing: .05em; text-transform: uppercase; font-weight: 600; color: var(--eosin);
            margin: 0 0 .25rem; display: flex; gap: .35rem; align-items: center; }
.notes ul { margin: 0; padding-left: 1.1rem; }
.notes li { font-size: .92rem; line-height: 1.55; margin: 0 0 .35rem; }
.takeaway { display: flex; gap: .7rem; align-items: flex-start; margin: .9rem 0 0; padding: .7rem .9rem; background: var(--hema-soft);
            border-radius: 6px; font-size: .98rem; line-height: 1.55; }
.takeaway .msr { color: var(--hema); font-size: 1.4rem; }
.caution { display: flex; gap: .55rem; border: 1px solid #ead9b0; padding: .6rem .8rem; margin: .8rem 0 0; font-size: .9rem; border-radius: 6px;
           line-height: 1.5; background: #fffaf0; }
.caution .msr { color: #8a5a00; font-size: 1.2rem; }
.facts { display: grid; grid-template-columns: minmax(9rem, 26%) 1fr; margin: 0; padding: 0 !important; }
.facts dt, .facts dd { padding: .55rem .3rem; border-bottom: 1px solid #eeebf3; margin: 0; font-size: .93rem; line-height: 1.55; }
.facts dt { font-family: 'Fira Code', monospace; font-size: .74rem; letter-spacing: .04em; text-transform: uppercase; color: var(--muted); padding-top: .7rem; }
.split { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .6rem; }
.split div { border: 1px solid var(--line); border-radius: 6px; padding: .6rem .8rem; background: #fff; }
.split b { font-family: 'Young Serif', Georgia, serif; font-size: 1.5rem; font-weight: 400; display: block; }
.split span { font-size: .86rem; color: var(--muted); }
.foot { margin: 2rem 0 .5rem; border-top: 2px solid var(--hema); display: flex; flex-wrap: wrap; font-size: .86rem; color: var(--muted); }
.foot > * { padding: .6rem 1rem .6rem 0; margin-right: 1rem; }
.foot b { color: var(--ink); }
.foot a { color: var(--hema); font-weight: 800; text-decoration: none; }
.foot a:hover { text-decoration: underline; }
.foot .credit { flex-basis: 100%; padding-top: 0; font-size: .8rem; color: var(--faint); }
</style>
"""


def inject_css() -> None:
    st.html(CSS + CONTROLS)


def icon(name: str) -> str:
    return f'<span class="msr" aria-hidden="true">{name}</span>'


def esc(text) -> str:
    return html.escape(str(text))


def page(code: str, name: str, title: str, lead: str) -> None:
    st.html(f'<p class="kicker"><b>{esc(code)}</b> · {esc(name)}</p><h1 class="title">{esc(title)}</h1><p class="lead">{lead}</p>')


@contextmanager
def panel(no: str, title: str, pictogram: str, sub: str = "", main: bool = False):
    with st.container(border=True, key=f"main_{no}" if main else None):
        st.html(f'<div class="lbl"><span class="no">{esc(no)}</span><p class="t">{esc(title)}</p>'
                f'<span class="ic">{icon(pictogram)}</span></div>' + (f'<p class="sub">{sub}</p>' if sub else ""))
        yield


def tiles(items, highlight=None) -> None:
    body = "".join(f'<div class="tile{" hl" if i == highlight else ""}"><p class="tile-l">{esc(l)}</p>'
                   f'<p class="tile-v">{v}</p><p class="tile-n">{n}</p></div>' for i, (l, v, n) in enumerate(items))
    st.html(f'<div class="tiles" style="--n:{len(items)}">{body}</div>')


def colour(name: str) -> str:
    return TISSUE.get(name, ("#575268", "help", name))[0]


def short(name: str) -> str:
    return TISSUE.get(name, ("", "", name))[2]


def tissue(name: str) -> str:
    c, ic, _ = TISSUE.get(name, ("#575268", "help", name))
    return f'<span class="tx" style="--c:{c};--s:{SOFT.get(name, "#f4f2f7")}">{icon(ic)}{esc(name)}</span>'


def verdict(name: str) -> str:
    c, ic, _ = TISSUE.get(name, ("#575268", "help", name))
    return f'<span class="verdict" style="--c:{c}">{icon(ic)}{esc(name)}</span>'


def is_cancer(name: str) -> bool:
    return name != "Benign tissue"


def notes(*items: str) -> None:
    st.html(f'<div class="notes"><p class="h">{icon("edit_note")}Lab notes</p><ul>' + "".join(f"<li>{i}</li>" for i in items) + "</ul></div>")


def takeaway(text: str) -> None:
    st.html(f'<div class="takeaway">{icon("lightbulb")}<div>{text}</div></div>')


def caution(text: str, pictogram: str = "info") -> None:
    st.html(f'<div class="caution">{icon(pictogram)}<div>{text}</div></div>')


def footer() -> None:
    st.html(f'<div class="foot"><span>Lung Cancer Detection · <b>Ahmad Hassan</b>, AI Engineer</span>'
            f'<a href="{NOTEBOOK_URL}" target="_blank">Notebook</a><a href="{CODE_URL}" target="_blank">App code</a>'
            f'<a href="{LEARN_URL}" target="_blank">Learn with Ahmad</a><span class="credit">{esc(CREDIT)}</span></div>')
