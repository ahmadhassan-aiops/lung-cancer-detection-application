"""LC-03 Accuracy: why the split is by photo, the candidates, the confusion matrix, recall by class, calibration."""

from __future__ import annotations

import numpy as np
import streamlit as st

from slide import data, ui

NAMES = {"frozen_features_logreg": "Frozen EfficientNet-B0 features + logistic regression", "efficientnet_b0": "EfficientNet-B0, fine-tuned"}


def _p(x, d: int = 0) -> str:
    return "-" if x is None else f"{x:.{d}%}"


def render() -> None:
    m = data.meta()
    classes, res, t, tp, c = m["classes"], m["results"], m["test"], m["test_by_photo"], m["counts"]
    cm = np.array(m["confusion"])
    cancer = np.array([ui.is_cancer(k) for k in classes])
    missed = int(cm[np.ix_(cancer, ~cancer)].sum())
    false_alarm = int(cm[np.ix_(~cancer, cancer)].sum())
    ui.page("LC-03", "Accuracy", "How well it reads tissue",
            f"Scored once on <b>{c['test_images']:,} test tiles</b> from {c['test_photos']} original photos that were set aside "
            "from the start. The model was chosen on separate validation photos by macro F1, which gives every class the "
            "same weight.")
    ui.tiles([("Tiles read right", _p(t["accuracy"], 1), "test tiles"),
              ("Photos read right", _p(tp["accuracy"], 1), "copies of a photo averaged"),
              ("Macro F1", f"{t['macro_f1']:.3f}", "every class counts the same"),
              ("Cancer read as benign", str(missed), f"of {int(cm[cancer].sum()):,} cancer tiles"),
              ("Benign read as cancer", str(false_alarm), f"of {int(cm[~cancer].sum()):,} benign tiles")], highlight=0)

    with ui.panel("01", "Why the split is by photo", "call_split",
                  "LC25000 made its 15,000 lung tiles by rotating and flipping 750 original photos about 20 times each.",
                  main=True):
        st.html(f'<div class="split"><div><b>{c["train_photos"]}</b><span>training photos ({c["train_images"]:,} tiles)</span></div>'
                f'<div><b>{c["val_photos"]}</b><span>validation photos ({c["val_images"]:,} tiles)</span></div>'
                f'<div><b>{c["test_photos"]}</b><span>test photos ({c["test_images"]:,} tiles)</span></div></div>')
        ui.notes("A random split of the 15,000 tiles would put copies of the same photo in training and test, so a test "
                 "score would partly measure memory. Here every tile follows its original photo (groups from LC25000-clean), "
                 f"so the test photos are truly unseen: {c['photos']} photos in all after grouping.",
                 f"Each training epoch uses {c['train_images_per_photo_per_epoch']} random copies of every training photo, "
                 "plus new rotations, flips, crops and colour shifts.")

    with ui.panel("02", "Candidates", "leaderboard", "Validation decides; the test set is scored once, for the chosen model "
                  "and the baseline."):
        rows = ""
        for k, v in res.items():
            test = t if k == m["chosen"] else v.get("test")
            rows += (f'<tr class="{"pick" if k == m["chosen"] else "base"}"><td>{NAMES.get(k, k)}{" (chosen)" if k == m["chosen"] else ""}</td>'
                     f'<td class="n">{_p(v["val"]["accuracy"], 1)}</td><td class="n">{v["val"]["macro_f1"]:.3f}</td>'
                     f'<td class="n">{_p(test["accuracy"], 1) if test else "-"}</td>'
                     f'<td class="n">{f"{test["macro_f1"]:.3f}" if test else "-"}</td></tr>')
        st.html('<table class="tbl"><thead><tr><th>Model</th><th class="n">Val accuracy</th><th class="n">Val macro F1</th>'
                f'<th class="n">Test accuracy</th><th class="n">Test macro F1</th></tr></thead><tbody>{rows}</tbody></table>')

    c1, c2 = st.columns([1.2, 1], gap="medium")
    with c1, ui.panel("03", "Where readings go wrong", "grid_on", "Rows: the label; columns: the class read. Test tiles."):
        body = "".join(f"<tr><td>{ui.tissue(a)}</td>" + "".join(
            f'<td class="v {"d" if i == j else ("e" if cm[i, j] else "")}">{int(cm[i, j]):,}</td>' for j in range(len(classes)))
            + "</tr>" for i, a in enumerate(classes))
        st.html('<table class="tbl mx"><thead><tr><th>Label</th>'
                + "".join(f'<th class="c">{ui.esc(ui.short(k))}</th>' for k in classes) + f"</tr></thead><tbody>{body}</tbody></table>")
        off = sorted(((int(cm[i, j]), classes[i], classes[j]) for i in range(len(classes)) for j in range(len(classes))
                      if i != j and cm[i, j]), reverse=True)
        if off:
            ui.notes(*[f"{n} {ui.esc(a)} {'tile' if n == 1 else 'tiles'} read as {ui.esc(b)}" for n, a, b in off[:3]])
    with c2, ui.panel("04", "Recall by class", "biotech", "Share of each class's test tiles read correctly."):
        rows = "".join(f'<tr><td>{ui.tissue(k)}</td><td class="n">{_p(t["recall"][k], 1)}</td><td class="n">{_p(tp["recall"][k], 1)}</td></tr>'
                       for k in classes)
        st.html('<table class="tbl"><thead><tr><th>Class</th><th class="n">Tiles</th><th class="n">Photos</th></tr></thead>'
                f'<tbody>{rows}</tbody></table>')
        st.html(f'<p class="sub" style="margin:.7rem 0 0">One-vs-rest ROC AUC on test tiles: <b>{t["roc_auc_ovr"]:.4f}</b>.</p>')

    with ui.panel("05", "Is the confidence honest?", "speed", f"Test tiles grouped by the confidence shown, after "
                  f"calibration with one temperature ({m['temperature']:.2f}) fitted on the validation tiles."):
        rows = "".join(f'<tr><td>{b["band"]}</td><td class="n">{b["n"]:,}</td><td class="n">{_p(b["mean_confidence"], 1)}</td>'
                       f'<td class="n">{_p(b["accuracy"], 1)}</td></tr>' for b in m["calibration"])
        st.html('<table class="tbl"><thead><tr><th>Confidence</th><th class="n">Tiles</th><th class="n">Average shown</th>'
                f'<th class="n">Read right</th></tr></thead><tbody>{rows}</tbody></table>')
    ui.footer()
