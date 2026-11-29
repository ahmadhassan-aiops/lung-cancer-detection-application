"""LC-05 Method: data, split, training, export and limits."""

from __future__ import annotations

import streamlit as st

from slide import data, ui


def render() -> None:
    m = data.meta()
    c = m["counts"]
    chosen = m["results"][m["chosen"]]
    facts = [
        ("Data", f"The lung part of LC25000: {c['images']:,} H&amp;E-stained tiles, 768 x 768 pixels, {c['per_class_images']['Benign tissue']:,} "
                 "each of benign tissue, adenocarcinoma and squamous cell carcinoma (Borkowski et al., 2019). The tiles were "
                 "made by rotating and flipping 750 original photos."),
        ("Grouping", f"LC25000-clean assigns every tile to its original photo ({c['photos']} groups after cleaning). All tiles "
                     "of a photo stay on the same side of the split, so no test photo was seen in training in any form."),
        ("Split", f"Photos split 70 / 15 / 15, stratified by class: {c['train_photos']} training, {c['val_photos']} validation "
                  f"and {c['test_photos']} test photos ({c['train_images']:,} / {c['val_images']:,} / {c['test_images']:,} tiles). "
                  f"Validation scores {c['val_images_scored']} tiles (4 per photo); the test set scores every tile, once, "
                  "after the model was chosen."),
        ("Candidates", f"Baseline: frozen ImageNet EfficientNet-B0 features with logistic regression. Main model: EfficientNet-B0 "
                       f"fine-tuned from ImageNet weights for {m['epochs']} epochs (AdamW, one-cycle learning rate, label "
                       f"smoothing), {c['train_images_per_photo_per_epoch']} random copies of each training photo per epoch, "
                       "with rotations, flips, random crops and colour shifts. The best epoch by validation macro F1 is kept."),
        ("Input", f"Tiles resized from 768 to {m['stored_size']} pixels for storage and to {m['input_size']} x {m['input_size']} "
                  "for the model; uploads are cut to their centre square first."),
        ("Chosen", f"EfficientNet-B0, {chosen['parameters'] / 1e6:.1f} million parameters, exported to ONNX ({m['onnx_mb']} MB) "
                   f"and run on CPU with onnxruntime; ONNX and PyTorch agree to {m['onnx_max_diff']:.0e} on the logits."),
        ("Confidence", f"Calibrated on the validation tiles with one temperature ({m['temperature']:.2f})."),
        ("Evidence map", "A class activation map (CAM): the last feature maps weighted by the chosen class's weights in the "
                         "final layer. It is exact for this network, which averages the maps and applies one linear layer."),
        ("Limits", "One public dataset from one source, one magnification, tiles rather than whole slides, and only three "
                   "classes: other lung cancers (such as small cell carcinoma), other stains or scanners are not covered, and "
                   "any image is still given one of the three classes. The labels describe each original photo. Uploaded "
                   "images are processed in memory and not stored. For learning and demonstration only, not for diagnosis."),
    ]
    ui.page("LC-05", "Method", "Data and method", "What the model learned from, how it was tested, and what it cannot do.")
    with ui.panel("01", "Facts", "description", main=True):
        st.html('<dl class="facts">' + "".join(f"<dt>{ui.esc(k)}</dt><dd>{v}</dd>" for k, v in facts) + "</dl>")
    ui.footer()
