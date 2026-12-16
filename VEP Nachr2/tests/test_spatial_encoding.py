import numpy as np
from vep_nachr2.features.spatial_encoding import spatial_encoding, structure_distance_matrix

# 6 rows: positions chosen so sequence separation matters; hand-made symmetric distance matrix (angstrom); NaN = unmapped / other gene
POS = np.array([10, 12, 40, 41, 80, 100])
Y = np.array([0, 1, 2, 2, 0, 1])
INF = np.nan
D = np.array([
    [0, 4, 8, 9, 30, INF],
    [4, 0, 6, 7, 25, INF],
    [8, 6, 0, 1, 12, INF],
    [9, 7, 1, 0, 11, INF],
    [30, 25, 12, 11, 0, INF],
    [INF] * 6,
], dtype=float)


def test_hand_computed_nonlocal_example():
    # query row 0 (pos 10); training rows 1..4. Row 1 is 4 A away but only 2 residues in sequence -> excluded (local).
    # Rows 2, 3 (GOF, GOF) at 8 and 9 A and far in sequence -> counted. Row 4 (LOF) at 30 A -> outside radius 10.
    enc = spatial_encoding(np.array([0]), np.array([1, 2, 3, 4]), D, POS, Y, loo=False)
    prior = np.bincount(Y[[1, 2, 3, 4]], minlength=3) / 4
    expect = (np.array([0, 0, 2]) + 3 * prior) / (2 + 3)
    assert np.allclose(enc[0, :3], expect)
    assert np.isclose(enc[0, 3], np.log1p(2))
    # nearest per class among eligible rows: LOF -> row 4 at 30 (cap 30), NNE -> none (cap 30), GOF -> row 2 at 8
    assert np.allclose(enc[0, 4:], [30, 30, 8])


def test_unmapped_row_gets_prior_and_zero_count():
    enc = spatial_encoding(np.array([5]), np.array([0, 1, 2, 3, 4]), D, POS, Y, loo=False)
    prior = np.bincount(Y[[0, 1, 2, 3, 4]], minlength=3) / 5
    assert np.allclose(enc[0, :3], prior) and np.isclose(enc[0, 3], 0) and np.allclose(enc[0, 4:], 30)


def test_loo_never_counts_itself_and_ignores_own_label():
    idx = np.arange(6)
    a = spatial_encoding(idx, idx, D, POS, Y, loo=True)
    y2 = Y.copy(); y2[2], y2[5] = Y[5], Y[2]  # swap with the unmapped row 5 (no 3D neighbours): class prior unchanged
    b = spatial_encoding(idx, idx, D, POS, y2, loo=True)
    assert np.allclose(a[2], b[2])  # row 2's own label does not enter its own encoding
    assert not np.allclose(a[0], b[0])  # but it does enter the encoding of its 3D neighbour (row 0, 8 A away)


def test_test_rows_never_use_test_labels():
    ti, te = np.array([0, 1, 2]), np.array([3, 4])
    a = spatial_encoding(te, ti, D, POS, Y, loo=False)
    y2 = Y.copy(); y2[te] = (y2[te] + 1) % 3
    assert np.allclose(a, spatial_encoding(te, ti, D, POS, y2, loo=False))


def test_structure_distance_matrix_real_structure():
    g = np.array(["CHRNA7"] * 3 + ["CHRNA1"]); p = np.array([100, 101, 270, 100])
    M = structure_distance_matrix(g, p)
    assert M.shape == (4, 4) and np.allclose(np.diag(M[:3, :3]), 0)
    assert np.allclose(M[:3, :3], M[:3, :3].T, equal_nan=True)
    assert 2.5 < M[0, 1] < 6.5          # consecutive residues: C-beta to C-beta of neighbours in the chain
    assert np.isnan(M[0, 3]) and np.isnan(M[3, 0])  # different genes never have a distance
