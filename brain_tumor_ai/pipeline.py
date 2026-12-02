"""Inference: step 1 identifies the plane, step 2 classifies the tumor."""

import pandas as pd

from brain_tumor_ai.preparation.data import CLASSES, PLANES
from brain_tumor_ai.preparation.images import load_batch


def predict(paths, plane_model, tumor_model, *, size=128, uncertain_below=0.8, use_plane=False):
    """Return plane, plane confidence and tumor class for each image path."""
    x = load_batch(paths, size)
    plane_prob = plane_model.predict(x, verbose=0)
    tumor_prob = tumor_model.predict([x, plane_prob] if use_plane else x, verbose=0)
    return pd.DataFrame(
        {
            "plane": [PLANES[i] for i in plane_prob.argmax(1)],
            "plane_confidence": plane_prob.max(1),
            "plane_uncertain": plane_prob.max(1) < uncertain_below,
            "tumor": [CLASSES[i] for i in tumor_prob.argmax(1)],
            "tumor_confidence": tumor_prob.max(1),
        }
    )
