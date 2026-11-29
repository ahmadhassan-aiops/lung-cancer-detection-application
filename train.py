"""Trains and compares lung tissue classifiers on LC25000, with a split that keeps every copy of a photo together,
picks one on the validation set, scores the test set once, calibrates the confidence and exports the model to ONNX.

    python train.py --images "<.../lung_image_sets>" --groups "<lc25000_image_groups.csv>"

LC25000 made its 15,000 lung images by rotating and flipping 750 original photos about 20 times each. A random split
puts copies of the same photo in training and test, so `--groups` (LC25000-clean, github.com/GeorgeBatch/LC25000-clean)
assigns every image to its original photo, and the split is made over photos, not images.

Candidates: frozen EfficientNet-B0 features + logistic regression (baseline) and EfficientNet-B0 fine-tuned end to end
(ImageNet weights from torchvision). Writes model/, data/ and samples/.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.transforms import v2 as T

ROOT = Path(__file__).resolve().parent
SEED, SIZE, STORE, EPOCHS, BATCH, PER_PHOTO = 42, 224, 256, 12, 32, 4
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
FOLDERS = {"lung_aca": "Adenocarcinoma", "lung_n": "Benign tissue", "lung_scc": "Squamous cell carcinoma"}
torch.manual_seed(SEED)
np.random.seed(SEED)


def shrink(images: Path, groups: pd.DataFrame, cache: Path) -> None:
    """Resizes the 768 px originals once to 256 px copies, so training reads small files."""
    cache.mkdir(parents=True, exist_ok=True)
    for row in groups.itertuples():
        out = cache / row.filename
        if not out.exists():
            Image.open(images / row.label / row.filename).convert("RGB").resize((STORE, STORE), Image.BILINEAR).save(out, quality=95)


class Tiles(Dataset):
    def __init__(self, files: list[Path], y: np.ndarray, train: bool):
        self.files, self.y = files, y
        # Tissue on a slide has no up or down, and stain strength varies between labs: rotations, flips, crops, colour.
        aug = [T.RandomResizedCrop(SIZE, scale=(0.6, 1.0)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
               T.RandomApply([T.RandomRotation(90)], p=0.5), T.ColorJitter(0.15, 0.15, 0.15, 0.04)] if train \
            else [T.Resize(SIZE)]
        self.tf = T.Compose([T.ToImage(), *aug, T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return self.tf(Image.open(self.files[i]).convert("RGB")), self.y[i]


def build(n: int) -> nn.Module:
    m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, n)
    return m


class WithMaps(nn.Module):
    """The exported graph: logits plus the last feature maps. EfficientNet-B0 averages those maps and applies one
    linear layer, so the app gets an exact class activation map (CAM) as classifier weights x maps, no gradients."""

    def __init__(self, m: nn.Module):
        super().__init__()
        self.m = m

    def forward(self, x):
        maps = self.m.features(x)
        return self.m.classifier(torch.flatten(self.m.avgpool(maps), 1)), maps


@torch.no_grad()
def logits_of(model: nn.Module, loader: DataLoader) -> np.ndarray:
    model.eval()
    return torch.cat([model(xb) for xb, _ in loader]).numpy()


def scores(y, pred, classes) -> dict:
    return {"accuracy": round(float(accuracy_score(y, pred)), 4),
            "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
            "recall": {c: round(float(r), 3) for c, r in zip(classes, recall_score(y, pred, average=None, labels=range(len(classes))))}}


def temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """One scalar that makes the softmax confidence match how often it is right on the validation set."""
    lt, yt = torch.tensor(logits), torch.tensor(y)
    t = torch.ones(1, requires_grad=True)
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=200)

    def step():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(lt / t.clamp(min=0.05), yt)
        loss.backward()
        return loss
    opt.step(step)
    return float(t.clamp(min=0.05).item())


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def pick(frame: pd.DataFrame, k: int, seed: int) -> pd.DataFrame:
    """Up to k images of each original photo."""
    return frame.sample(frac=1.0, random_state=seed).groupby("group_id").head(k).sort_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, type=Path, help="folder with lung_aca, lung_n and lung_scc")
    ap.add_argument("--groups", required=True, type=Path, help="lc25000_image_groups.csv from LC25000-clean")
    ap.add_argument("--cache", type=Path, default=None, help="where to keep the 256 px copies")
    args = ap.parse_args()
    cache = args.cache or args.images.parent / "lung_256"
    logf = open(ROOT / "train_log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    groups = pd.read_csv(args.groups)
    groups = groups[groups["tissue"] == "lung"].reset_index(drop=True)
    t0 = time.time()
    shrink(args.images, groups, cache)
    log(f"images {len(groups)} from {groups['group_id'].nunique()} original photos | resized in {time.time() - t0:.0f}s")
    classes = [FOLDERS[k] for k in sorted(FOLDERS)]
    groups["y"] = groups["label"].map(lambda k: classes.index(FOLDERS[k]))

    # Split the original photos 70 / 15 / 15, stratified by class; every image follows its photo.
    photos = groups.groupby("group_id")["y"].first()
    tr_p, te_p = train_test_split(photos.index, test_size=0.15, stratify=photos, random_state=SEED)
    tr_p, va_p = train_test_split(tr_p, test_size=0.15 / 0.85, stratify=photos[tr_p], random_state=SEED)
    part = {"train": groups[groups.group_id.isin(tr_p)], "val": groups[groups.group_id.isin(va_p)],
            "test": groups[groups.group_id.isin(te_p)]}
    assert not (set(tr_p) & set(va_p) or set(tr_p) & set(te_p) or set(va_p) & set(te_p))
    log(" | ".join(f"{k} {len(v)} images from {v.group_id.nunique()} photos" for k, v in part.items()))

    files = lambda f: [cache / n for n in f["filename"]]
    val = pick(part["val"], PER_PHOTO, SEED)  # validation: 4 fixed copies per photo, so every photo counts alike
    test = part["test"]                       # test: every image of every test photo
    val_dl = DataLoader(Tiles(files(val), val.y.to_numpy(), False), batch_size=64)
    test_dl = DataLoader(Tiles(files(test), test.y.to_numpy(), False), batch_size=64)
    yv, yt = val.y.to_numpy(), test.y.to_numpy()

    # Baseline: frozen ImageNet EfficientNet-B0 features + logistic regression
    feat = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    feat.classifier = nn.Identity()
    base_tr = pick(part["train"], PER_PHOTO, SEED)
    ftr = logits_of(feat, DataLoader(Tiles(files(base_tr), base_tr.y.to_numpy(), False), batch_size=64))
    lr = LogisticRegression(max_iter=5000, C=0.5).fit(ftr, base_tr.y)
    results = {"frozen_features_logreg": {"val": scores(yv, lr.predict(logits_of(feat, val_dl)), classes)}}
    log(f"baseline val: {results['frozen_features_logreg']['val']}")

    # Fine-tune: each epoch sees 4 new random copies of every training photo
    model = build(len(classes))
    steps = EPOCHS * -(-part["train"].group_id.nunique() * PER_PHOTO // BATCH)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps + 5, pct_start=0.2)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    best, best_state, history, start = -1.0, None, [], 1
    ckpt = cache.parent / "lung_checkpoint.pt"   # resume point, so a stopped run loses at most one epoch
    if ckpt.exists():
        saved = torch.load(ckpt, weights_only=False)
        model.load_state_dict(saved["model"]); opt.load_state_dict(saved["opt"]); sched.load_state_dict(saved["sched"])
        best, best_state, history, start = saved["best"], saved["best_state"], saved["history"], saved["epoch"] + 1
        log(f"resumed after epoch {saved['epoch']} (best validation macro F1 so far {best})")
    for ep in range(start, EPOCHS + 1):
        ep_tr = pick(part["train"], PER_PHOTO, SEED + ep)
        train_dl = DataLoader(Tiles(files(ep_tr), ep_tr.y.to_numpy(), True), batch_size=BATCH, shuffle=True)
        model.train()
        t0, total = time.time(), 0.0
        for xb, yb in train_dl:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(yb)
        s = scores(yv, logits_of(model, val_dl).argmax(1), classes)
        history.append({"epoch": ep, "loss": round(total / len(ep_tr), 4), "val_accuracy": s["accuracy"],
                        "val_macro_f1": s["macro_f1"], "seconds": round(time.time() - t0, 1)})
        log(f"efficientnet_b0 epoch {ep}: {history[-1]}")
        if s["macro_f1"] > best:
            best, best_state = s["macro_f1"], {k: v.clone() for k, v in model.state_dict().items()}
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep,
                    "best": best, "best_state": best_state, "history": history}, ckpt)
    model.load_state_dict(best_state)
    val_logits = logits_of(model, val_dl)
    results["efficientnet_b0"] = {"val": scores(yv, val_logits.argmax(1), classes), "history": history,
                                  "parameters": sum(p.numel() for p in model.parameters())}

    chosen = max(results, key=lambda m: (results[m]["val"]["macro_f1"], results[m]["val"]["accuracy"]))
    log(f"chosen by validation macro F1: {chosen}")
    assert chosen == "efficientnet_b0", "the app ships the fine-tuned network; the baseline won, so stop and look"
    temp = temperature(val_logits, yv)

    # The test set, once
    test_logits = logits_of(model, test_dl)
    prob = softmax(test_logits / temp)
    pred = prob.argmax(1)
    test_scores = scores(yt, pred, classes)
    test_scores["roc_auc_ovr"] = round(float(roc_auc_score(yt, prob, multi_class="ovr")), 4)
    # Per original photo: average the probabilities of its copies
    by_photo = pd.DataFrame(prob, columns=classes).assign(g=test.group_id.to_numpy(), y=yt).groupby("g").mean()
    photo_scores = scores(by_photo["y"].astype(int), by_photo[classes].to_numpy().argmax(1), classes)
    results["frozen_features_logreg"]["test"] = scores(yt, lr.predict(logits_of(feat, test_dl)), classes)
    log(f"test images: {test_scores} | photos: {photo_scores} | temperature {temp:.3f}")

    # Export to ONNX with the feature maps, and check it gives the same answers
    (ROOT / "model").mkdir(exist_ok=True)
    onnx_path = ROOT / "model" / "lung_cancer_detection.onnx"
    model.eval()
    torch.onnx.export(WithMaps(model), torch.randn(1, 3, SIZE, SIZE), onnx_path, input_names=["image"],
                      output_names=["logits", "maps"], dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}, "maps": {0: "batch"}},
                      opset_version=17, dynamo=False)
    np.save(ROOT / "model" / "cam_weights.npy", model.classifier[1].weight.detach().numpy().astype(np.float32))
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    xb = next(iter(test_dl))[0].numpy()
    diff = float(np.abs(sess.run(None, {"image": xb})[0] - test_logits[: len(xb)]).max())
    log(f"onnx max logit difference: {diff:.2e}")

    conf = prob.max(1)
    bands = []
    for lo, hi in [(0, .6), (.6, .8), (.8, .95), (.95, 1.01)]:
        m = (conf >= lo) & (conf < hi)
        bands.append({"band": f"{int(lo * 100)}-{min(int(hi * 100), 100)}%", "n": int(m.sum()),
                      "mean_confidence": round(float(conf[m].mean()), 3) if m.any() else None,
                      "accuracy": round(float((pred[m] == yt[m]).mean()), 3) if m.any() else None})

    # Ship the test predictions and one copy of a few test photos per class (never training photos)
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "samples").mkdir(exist_ok=True)
    pd.DataFrame({"filename": test.filename.to_numpy(), "photo": test.group_id.to_numpy(),
                  "label": [classes[i] for i in yt], "pred": [classes[i] for i in pred],
                  "confidence": conf.round(4), **{f"p_{c}": prob[:, j].round(4) for j, c in enumerate(classes)}}
                 ).to_csv(ROOT / "data" / "test_predictions.csv", index=False)
    samples = []
    for c, name in enumerate(classes):
        shown = test[test.y == c].drop_duplicates("group_id").sample(8, random_state=SEED)
        for row in shown.itertuples():
            out = f"{Path(row.filename).stem}.jpg"
            shutil.copyfile(cache / row.filename, ROOT / "samples" / out)  # the exact bytes that were scored
            samples.append({"file": out, "photo": int(row.group_id), "label": name})

    meta = {
        "classes": classes, "folders": FOLDERS, "input_size": SIZE, "stored_size": STORE, "mean": MEAN, "std": STD,
        "temperature": round(temp, 4), "chosen": chosen, "selection": "highest validation macro F1, then accuracy",
        "counts": {"images": int(len(groups)), "photos": int(groups.group_id.nunique()),
                   "per_class_images": {c: int((groups.y == j).sum()) for j, c in enumerate(classes)},
                   "per_class_photos": {c: int(photos.eq(j).sum()) for j, c in enumerate(classes)},
                   **{f"{k}_images": int(len(v)) for k, v in part.items()},
                   **{f"{k}_photos": int(v.group_id.nunique()) for k, v in part.items()},
                   "val_images_scored": int(len(val)), "train_images_per_photo_per_epoch": PER_PHOTO},
        "results": results, "test": test_scores, "test_by_photo": photo_scores,
        "confusion": confusion_matrix(yt, pred, labels=range(len(classes))).tolist(),
        "calibration": bands, "onnx_max_diff": diff, "onnx_mb": round(onnx_path.stat().st_size / 1e6, 2),
        "samples": samples, "epochs": EPOCHS,
    }
    (ROOT / "model" / "metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log("done")


if __name__ == "__main__":
    main()
