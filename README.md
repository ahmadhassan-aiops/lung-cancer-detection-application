# Lung Cancer Detection: from lung tissue images

**Live app:** [lung-cancer-detection-application.streamlit.app](https://lung-cancer-detection-application.streamlit.app/) · **Notebook and project folder:** [AIOPS-Portfolio-Projects](https://github.com/ahmadhassan-aiops/AIOPS-Portfolio-Projects/tree/main/4.%20Computer%20Vision%20Projects/Lung%20Cancer%20Detection)

Lung Cancer Detection, by **Ahmad Hassan** (AI Engineer), reads a square tile of H&E-stained lung tissue as **benign tissue,
adenocarcinoma or squamous cell carcinoma**, shows how sure it is, and highlights where in the tile the evidence sits.
For learning and demonstration only, not for diagnosis.

| EfficientNet-B0, fine-tuned, 2,188 test tiles from 111 unseen photos | |
|---|---|
| Tiles read right | 97.6% (frozen features + logistic regression: 96.7%) |
| Photos read right (copies averaged) | 99.1% (110 of 111) |
| Macro F1 / ROC AUC (one vs rest) | 0.976 / 0.999 |
| Cancer tiles read as benign | 0 of 1,446 |
| Benign tiles read as cancer | 1 of 742 |
| Right when confidence is 95% or more | 99.5% (2,045 tiles) |
| Model | ONNX, 16 MB, CPU with onnxruntime |

- **Examine**: a test tile or your own upload; the class, cancer or no cancer, confidence, and a class activation map.
- **Slides**: 24 test tiles, each from a different unseen photo, with the class read; wrong readings outlined.
- **Accuracy**: why the split is by photo, the candidates, where readings go wrong, recall, whether the confidence is honest.
- **Tissue**: the three classes, what each looks like on an H&E slide, with recall and the most common confusion.
- **Method**: data, grouping, split, training, export and limits.

## How it was built

LC25000's 15,000 lung tiles were made by rotating and flipping 750 original photos about 20 times each, so a random
split puts copies of the same photo in training and test (with an 80/20 random split, every test tile has a copy in
training). `train.py` uses the groups from [LC25000-clean](https://github.com/GeorgeBatch/LC25000-clean) to split the
740 grouped photos 70/15/15 by class, so no test photo was seen in training in any form. It compares frozen ImageNet
EfficientNet-B0 features with logistic regression against EfficientNet-B0 fine-tuned end to end (12 epochs, AdamW,
one-cycle learning rate, label smoothing; each epoch draws 4 random copies of every training photo with rotation, flip,
crop and colour augmentation). The best epoch by validation macro F1 is scored once on the test set, calibrated with
one temperature on validation tiles and exported to ONNX with its last feature maps; ONNX and PyTorch agree to within
3e-6 on the logits. Because the network averages those maps and applies one linear layer, the app computes an exact
class activation map from them, with no gradients and no PyTorch.

This project replaces an earlier "lung cancer prediction" model trained on a 1,000-row symptom table that reported
100% accuracy; 848 of its rows were duplicates. The notebook explains the change and re-scores the exported model on
every test tile independently.

## Why this stack

| Need | Choice |
|---|---|
| A test score that is not memory | **Split by original photo** with LC25000-clean groups; validation chooses, the test set is scored once |
| High accuracy from 517 training photos | **Transfer learning** from ImageNet (torchvision), fine-tuned end to end |
| A light app on a free CPU host | **ONNX** + **onnxruntime** (no PyTorch or TensorFlow at run time) |
| A confidence worth showing | Temperature scaling on validation tiles; the app says "needs a closer look" below 80% |
| Show what the model used | **Class activation map**, exact for this architecture, computed from the ONNX outputs |
| Trust that the shipped model is the evaluated one | **pytest** + GitHub Actions: the ONNX model reproduces the saved test predictions on the sample tiles; the map is checked; uploads are checked; every page renders |

## Run it

```
pip install -r requirements.txt
streamlit run app.py
pip install -r requirements-dev.txt && pytest
pip install torch torchvision scikit-learn onnx
python train.py --images "<.../lung_image_sets>" --groups "<lc25000_image_groups.csv>"    # optional: retrain (about 25 minutes on CPU)
```

Images: the lung part of LC25000 (A. A. Borkowski et al., 2019, arXiv:1912.12142). The sample tiles in `samples/`
are 256 px copies of 24 test tiles. Uploaded images are processed in memory and not stored. One public dataset, one
magnification, three classes: other stains, scanners or lung cancers will be read less reliably. This app is a
portfolio demonstration, not a medical device.
