"""Macro-F1 and accuracy, overall and per group."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


def score(y_true, y_pred, labels) -> dict:
    f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    return {
        "n": int(len(y_true)),
        "macro_f1": float(f1),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def score_by_group(y_true, y_pred, groups, labels) -> pd.DataFrame:
    """One row per group. Macro-F1 covers only the classes present in that group."""
    y_true, y_pred, groups = map(np.asarray, (y_true, y_pred, groups))
    rows = {}
    for group in sorted(set(groups)):
        m = groups == group
        present = [c for c in labels if (y_true[m] == c).any()]
        rows[group] = score(y_true[m], y_pred[m], present) | {"classes": len(present)}
    return pd.DataFrame(rows).T


def require_unscored(report_path: Path, enabled: bool) -> bool:
    """Gate for the test set: off by default, and refused once a result exists."""
    if not enabled:
        return False
    if Path(report_path).exists():
        raise RuntimeError(f"Testing was already scored, see {Path(report_path).name}")
    return True
