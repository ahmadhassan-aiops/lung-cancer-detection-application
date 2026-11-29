"""Lung tissue classifier for the app: an ONNX model run on CPU with onnxruntime, no deep learning framework needed.

The ONNX graph returns the logits and the last feature maps. The network averages those maps and applies one linear
layer, so weights x maps is an exact class activation map (CAM): where in the tile the evidence for a class sits.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 8_000_000
# The overlay ramp: deep teal for weak evidence, warm yellow for strong (reads on pink and purple stains).
LOW, HIGH = np.array([12, 110, 105], dtype=np.float32), np.array([255, 214, 64], dtype=np.float32)


class Classifier:
    def __init__(self, folder: Path = ROOT / "model"):
        import onnxruntime as ort

        self.meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        self.session = ort.InferenceSession(str(folder / "lung_cancer_detection.onnx"), providers=["CPUExecutionProvider"])
        self.weights = np.load(folder / "cam_weights.npy")
        self.classes: list[str] = self.meta["classes"]
        self.size: int = self.meta["input_size"]
        self.mean = np.array(self.meta["mean"], dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(self.meta["std"], dtype=np.float32).reshape(3, 1, 1)
        self.temperature: float = self.meta["temperature"]

    def square(self, image: Image.Image) -> Image.Image:
        """The centre square of the photo, the shape the model was trained on."""
        image = ImageOps.exif_transpose(image).convert("RGB")
        side = min(image.size)
        return ImageOps.fit(image, (side, side), centering=(0.5, 0.5))

    def prepare(self, image: Image.Image) -> np.ndarray:
        """Centre square, resized to the training size, scaled and normalised like the test tiles."""
        image = self.square(image).resize((self.size, self.size), Image.BILINEAR)
        arr = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
        return ((arr - self.mean) / self.std)[None].astype(np.float32)

    def read(self, image: Image.Image) -> tuple[dict[str, float], np.ndarray]:
        """Calibrated probabilities (most likely first) and the feature maps."""
        logits, maps = self.session.run(None, {"image": self.prepare(image)})
        z = logits[0] / self.temperature
        e = np.exp(z - z.max())
        p = e / e.sum()
        return dict(sorted(zip(self.classes, map(float, p)), key=lambda kv: -kv[1])), maps[0]

    def probabilities(self, image: Image.Image) -> dict[str, float]:
        return self.read(image)[0]

    def heat(self, maps: np.ndarray, label: str) -> np.ndarray:
        """CAM for one class on the 7 x 7 grid, scaled 0 to 1 (only evidence for the class, not against it)."""
        cam = np.tensordot(self.weights[self.classes.index(label)], maps, axes=(0, 0))
        cam = np.maximum(cam, 0)
        return cam / cam.max() if cam.max() > 0 else cam

    def overlay(self, image: Image.Image, maps: np.ndarray, label: str, size: int = 448, strength: float = 0.6) -> Image.Image:
        """The tile with the class activation map laid over it."""
        base = self.square(image).resize((size, size), Image.BILINEAR)
        h = np.asarray(Image.fromarray((self.heat(maps, label) * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC),
                       dtype=np.float32)[..., None] / 255.0
        colour = LOW + (HIGH - LOW) * h
        alpha = strength * np.clip(h * 1.4 - 0.15, 0, 1)
        out = np.asarray(base, dtype=np.float32) * (1 - alpha) + colour * alpha
        return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def open_image(data: bytes) -> Image.Image:
    """An uploaded image, or ValueError with a readable message."""
    if len(data) > MAX_BYTES:
        raise ValueError("The image is larger than 8 MB")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError) as err:
        raise ValueError("This file is not an image the app can read") from err
    if min(image.size) < 96:
        raise ValueError("The image is too small (at least 96 pixels on each side)")
    return image
