"""Find identical and near identical images across two lists of files."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


@dataclass
class Signatures:
    sha: np.ndarray
    dhash: np.ndarray  # (n, 64) bits
    vector: np.ndarray  # (n, 4096) centred, unit norm


def signatures(frame: pd.DataFrame) -> Signatures:
    bits, vectors = [], []
    for path in frame["path"]:
        with Image.open(path) as im:
            gray = im.convert("L")
            small = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS), np.int16)
            thumb = np.asarray(gray.resize((64, 64), Image.Resampling.LANCZOS), np.float32)
        bits.append((small[:, 1:] > small[:, :-1]).ravel())
        v = thumb.ravel() - thumb.mean()
        vectors.append(v / (np.linalg.norm(v) + 1e-9))
    return Signatures(frame["sha256"].to_numpy(), np.stack(bits), np.stack(vectors))


def correlation(a: Signatures, b: Signatures) -> np.ndarray:
    return a.vector @ b.vector.T


def same_bytes(a: Signatures, b: Signatures) -> np.ndarray:
    return a.sha[:, None] == b.sha[None, :]


def near_duplicates(a: Signatures, b: Signatures, min_r: float) -> np.ndarray:
    """dHash distance 0 and correlation at or above `min_r` (rule of notebook 01)."""
    x, y = a.dhash.astype(np.float32), b.dhash.astype(np.float32)
    distance = x @ (1 - y).T + (1 - x) @ y.T
    return (distance == 0) & (correlation(a, b) >= min_r)


def near_duplicate_groups(a: Signatures, min_r: float) -> np.ndarray:
    """Cluster id per file: equal bytes or near duplicates (same rule as above) share an id."""
    linked = same_bytes(a, a) | near_duplicates(a, a, min_r)
    return connected_components(csr_matrix(linked), directed=False)[1]


def close_to_any(a: Signatures, b: Signatures, min_r: float) -> np.ndarray:
    """For each file of `a`: is any file of `b` equal, near duplicate or highly correlated?"""
    hit = same_bytes(a, b) | near_duplicates(a, b, min_r) | (correlation(a, b) >= min_r)
    return hit.any(axis=1)


def transfer_plane(target: Signatures, source: Signatures, planes, min_r: float) -> np.ndarray:
    """Plane of the matching source files, or an empty string when none or they disagree."""
    hit = same_bytes(target, source) | (correlation(target, source) >= min_r)
    planes = np.asarray(planes)
    found = [set(planes[row]) for row in hit]
    return np.array([s.pop() if len(s) == 1 else "" for s in found], dtype=object)
