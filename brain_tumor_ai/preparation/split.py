"""Train and validation split of the Training tree, grouped by file hash."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def assign_splits(
    frame: pd.DataFrame, val_fraction: float = 0.2, seed: int = 42, groups=None
) -> pd.Series:
    """Return `train` or `val` per row. Rows with the same group always share a side.

    `groups` defaults to the file hash. Pass near-duplicate cluster ids to keep copies together.
    """
    if set(frame["tree"]) != {"Training"}:
        raise ValueError("assign_splits accepts only files from the Training tree")
    groups = frame["sha256"] if groups is None else groups
    splitter = StratifiedGroupKFold(
        n_splits=round(1 / val_fraction), shuffle=True, random_state=seed
    )
    _, val_idx = next(splitter.split(frame, frame["label"], groups=groups))
    part = np.full(len(frame), "train", dtype=object)
    part[val_idx] = "val"
    return pd.Series(part, index=frame.index, name="part")


def require_disjoint(fit: pd.DataFrame, evaluate: pd.DataFrame) -> None:
    """Refuse a fit set and an evaluation set that share a path or a file hash."""
    for column in ("path", "sha256"):
        shared = set(fit[column]) & set(evaluate[column])
        if shared:
            raise ValueError(f"{len(shared)} {column} value(s) appear in both sets")


def require_part(frame: pd.DataFrame, part: str) -> None:
    """Refuse a frame that contains rows from outside `part`."""
    if "part" not in frame or set(frame["part"]) != {part}:
        raise ValueError(f"expected only '{part}' rows")
