"""The two-step pipeline runs end to end on synthetic images."""

import numpy as np
from PIL import Image

from brain_tumor_ai.modeling.cnn import build_cnn
from brain_tumor_ai.pipeline import predict


def test_pipeline_runs_with_and_without_plane_input(tmp_path):
    path = tmp_path / "x.png"
    Image.fromarray(np.zeros((40, 50), dtype=np.uint8)).save(path)
    plane = build_cnn(3, size=32)
    for use_plane in (False, True):
        tumor = build_cnn(4, size=32, extra=3 if use_plane else 0)
        out = predict([path], plane, tumor, size=32, use_plane=use_plane)
        assert out.loc[0, "plane"] in {"ax", "co", "sa"}
        assert out.loc[0, "tumor"] in {"glioma", "meningioma", "notumor", "pituitary"}
