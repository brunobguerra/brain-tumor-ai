"""List the image trees on disk. Nothing here modifies `data/raw/`."""

import hashlib
from pathlib import Path

import pandas as pd

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
PLANES = ["ax", "co", "sa"]
SUFFIXES = {".jpg", ".jpeg", ".png"}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def list_nickparvar(root: Path, tree: str) -> pd.DataFrame:
    """Files of one official tree (`Training` or `Testing`), ordered by class and name."""
    root = Path(root)
    rows = [
        {"path": str(p), "name": p.relative_to(root).as_posix(), "tree": tree, "label": c}
        for c in CLASSES
        for p in sorted((root / tree / c).iterdir())
        if p.suffix.lower() in SUFFIXES
    ]
    frame = pd.DataFrame(rows)
    frame["sha256"] = [sha256(p) for p in frame["path"]]
    return frame


def list_brisc(root: Path) -> pd.DataFrame:
    """BRISC classification files. The plane code is part of the file name."""
    rows = []
    for p in sorted(Path(root).rglob("*.jpg")):
        parts = p.stem.split("_")  # brisc2025_train_00001_gl_ax_t1
        rows.append(
            {
                "path": str(p),
                "name": p.name,
                "label": p.parent.name.replace("no_tumor", "notumor"),
                "plane": parts[-2],
            }
        )
    frame = pd.DataFrame(rows)
    frame["sha256"] = [sha256(p) for p in frame["path"]]
    return frame
