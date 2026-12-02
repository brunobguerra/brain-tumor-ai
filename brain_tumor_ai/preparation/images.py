"""Baseline image contract: grayscale, resize, divide by 255. Nothing is fitted."""

from pathlib import Path

import cv2
import numpy as np


def load_image(path: Path, size: int = 128) -> np.ndarray:
    gray = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"cannot decode {Path(path).name}")
    resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    return (resized.astype(np.float32) / 255.0)[..., None]


def load_batch(paths, size: int = 128) -> np.ndarray:
    return np.stack([load_image(p, size) for p in paths])
