"""Leakage and contract checks on synthetic images. No real MRI."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from brain_tumor_ai.evaluation.metrics import require_unscored, score_by_group
from brain_tumor_ai.preparation import matching
from brain_tumor_ai.preparation.data import list_brisc, sha256
from brain_tumor_ai.preparation.images import load_image
from brain_tumor_ai.preparation.matching import close_to_any, signatures, transfer_plane
from brain_tumor_ai.preparation.split import assign_splits, require_disjoint, require_part


def training_frame(n_per_class=50):
    rows = [
        {"tree": "Training", "label": c, "sha256": f"{c}-{i // 2 if i < 10 else i}"}
        for c in ("a", "b")
        for i in range(n_per_class)
    ]
    return pd.DataFrame(rows)


def noise(path, seed):
    a = np.random.default_rng(seed).integers(0, 255, (64, 64), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path)
    return {"path": str(path), "sha256": sha256(path)}


def test_split_keeps_hash_groups_together_and_is_stratified():
    frame = training_frame()
    frame["part"] = assign_splits(frame)
    assert frame.groupby("sha256")["part"].nunique().max() == 1
    share = frame.groupby("label")["part"].apply(lambda s: (s == "val").mean())
    assert share.between(0.15, 0.25).all()


def test_split_keeps_near_duplicate_clusters_together(tmp_path):
    rows = [noise(tmp_path / f"n{i}.png", i) for i in range(10)]
    rows += [noise(tmp_path / f"copy{i}.png", i) for i in range(5)]  # same pixels as n0..n4
    frame = pd.DataFrame(rows)
    frame["tree"], frame["label"] = "Training", ["a", "b"] * 7 + ["a"]
    frame["sha256"] = [f"u{i}" for i in range(len(frame))]  # unique, so hash groups split copies
    groups = matching.near_duplicate_groups(matching.signatures(frame), 0.95)
    assert all(groups[i] == groups[10 + i] for i in range(5))
    assert len(set(groups)) == 10
    frame["part"] = assign_splits(frame, 0.2, groups=groups)
    assert frame.groupby(groups)["part"].nunique().max() == 1


def test_split_is_reproducible():
    frame = training_frame()
    assert assign_splits(frame).equals(assign_splits(frame))


def test_split_refuses_testing_files():
    frame = training_frame()
    frame.loc[0, "tree"] = "Testing"
    with pytest.raises(ValueError):
        assign_splits(frame)


def test_require_part_refuses_mixed_rows():
    with pytest.raises(ValueError):
        require_part(pd.DataFrame({"part": ["train", "val"]}), "train")


def test_same_path_or_hash_in_train_and_test_is_refused():
    train = pd.DataFrame({"path": ["a.png", "b.png"], "sha256": ["h1", "h2"]})
    clean = pd.DataFrame({"path": ["c.png"], "sha256": ["h3"]})
    same_path = pd.DataFrame({"path": ["a.png"], "sha256": ["h9"]})
    same_hash = pd.DataFrame({"path": ["z.png"], "sha256": ["h2"]})
    require_disjoint(train, clean)
    with pytest.raises(ValueError, match="path"):
        require_disjoint(train, same_path)
    with pytest.raises(ValueError, match="sha256"):
        require_disjoint(train, same_hash)


def test_load_image_contract(tmp_path):
    noise(tmp_path / "x.png", 0)
    x = load_image(tmp_path / "x.png", 128)
    assert x.shape == (128, 128, 1) and x.dtype == np.float32
    assert 0.0 <= x.min() and x.max() <= 1.0


def test_matching_finds_copies_and_refuses_conflicting_planes(tmp_path):
    target = pd.DataFrame([noise(tmp_path / "t0.png", 0), noise(tmp_path / "t1.png", 1)])
    source = pd.DataFrame([noise(tmp_path / "s0.png", 0), noise(tmp_path / "s2.png", 2)])
    a, b = signatures(target), signatures(source)
    assert close_to_any(a, b, 0.95).tolist() == [True, False]
    assert transfer_plane(a, b, ["ax", "co"], 0.97).tolist() == ["ax", ""]
    twice = pd.DataFrame([noise(tmp_path / "d0.png", 0), noise(tmp_path / "d1.png", 0)])
    assert transfer_plane(a, signatures(twice), ["ax", "co"], 0.97)[0] == ""


def test_brisc_plane_and_class_come_from_the_path(tmp_path):
    noise(tmp_path / "train" / "no_tumor" / "brisc2025_train_00001_nt_sa_t1.jpg", 0)
    frame = list_brisc(tmp_path)
    assert frame.loc[0, ["label", "plane"]].tolist() == ["notumor", "sa"]


def test_test_set_gate(tmp_path):
    report = tmp_path / "test_metrics.json"
    assert require_unscored(report, enabled=False) is False
    assert require_unscored(report, enabled=True) is True
    report.write_text("{}")
    with pytest.raises(RuntimeError):
        require_unscored(report, enabled=True)


def test_group_scores_use_only_present_classes():
    out = score_by_group(["a", "a", "b"], ["a", "a", "b"], ["x", "x", "y"], ["a", "b"])
    assert out.loc["x", "macro_f1"] == 1.0 and out.loc["x", "classes"] == 1
