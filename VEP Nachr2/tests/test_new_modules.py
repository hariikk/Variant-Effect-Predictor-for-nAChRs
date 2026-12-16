"""Tests for the December-2026 additions: structural alignment, AdaBoost registry entry, verified new rows."""
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from vep_nachr2.features.struct_align import kabsch, structural_align
from vep_nachr2.models.registry import build_model

ROOT = Path(__file__).resolve().parents[1]


def test_kabsch_recovers_rigid_motion():
    rng = np.random.RandomState(0); P = rng.randn(30, 3)
    th = 0.7; R0 = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]]); Q = P @ R0.T + np.array([1.0, -2.0, 3.0])
    R, t = kabsch(P, Q)
    assert np.allclose(P @ R.T + t, Q, atol=1e-6)


def test_structural_align_identical_chains_is_identity():
    rng = np.random.RandomState(1); steps = rng.randn(60, 3); A = np.cumsum(steps / np.linalg.norm(steps, axis=1)[:, None] * 3.8, axis=0)
    seq = "ACDEFGHIKLMNPQRSTVWY" * 3
    pairs, R, t, tm, dist = structural_align(A, seq, A.copy(), seq)
    assert tm > 0.95 and all(i == j for i, j in pairs)


def test_adaboost_builds_and_predicts_three_classes():
    m = build_model("adaboost", {"n_estimators": 20, "learning_rate": 0.3, "max_depth": 2})
    rng = np.random.RandomState(0); X = rng.rand(90, 6); y = np.repeat([0, 1, 2], 30); m.fit(X, y)
    assert m.predict_proba(X[:4]).shape == (4, 3)


@pytest.mark.skipif(not (ROOT / "data/raw/plus/final_mapped.xlsx").exists(), reason="plus dataset not built")
def test_new_rows_have_consistent_wildtype_and_labels():
    from vep_nachr2.data.reference import load_reference_sequence
    a = pd.read_excel(ROOT / "data/raw/plus/final_mapped.xlsx", sheet_name="unique_variants")
    n = a[a["Entry by"] == "CC-verified-2026-12"]
    assert len(n) > 100 and set(n.Effect) <= {"LOF", "GOF", "No net effect"}
    for r in n.itertuples():
        ref = load_reference_sequence(r._2).upper()
        assert ref[int(r._4) - 1] == r._5, (r._2, r._4, r._5)   # wild-type residue equals the human reference at the mapped position
