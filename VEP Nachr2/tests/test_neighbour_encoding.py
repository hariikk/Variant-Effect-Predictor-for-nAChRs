import numpy as np
from vep_nachr2.features.neighbour_encoding import neighbour_encoding, add_neighbour_encoding

GENE = np.array(["A"] * 6 + ["B"] * 2)
POS = np.array([10, 12, 14, 30, 11, 50, 10, 11])
Y = np.array([0, 0, 2, 1, 1, 2, 2, 2])


def test_hand_computed_example_no_loo():
    # query = row 0 (gene A, pos 10); training = rows 1..5 of gene A + the two gene-B rows
    ti = np.array([1, 2, 3, 4, 5, 6, 7])
    enc = neighbour_encoding(np.array([0]), ti, GENE, POS, Y, loo=False)
    # same gene, |d|<=5: row1 (pos12, LOF), row2 (pos14, GOF), row4 (pos11, NNE) -> one of each class
    prior = np.bincount(Y[ti], minlength=3) / len(ti)
    expect = (np.array([1, 1, 1]) + 3 * prior) / (3 + 3)
    assert np.allclose(enc[0, :3], expect)
    assert np.isclose(enc[0, 3], np.log1p(3))
    assert np.allclose(enc[0, 4:], [2, 1, 4])  # nearest LOF 2 away (pos12), NNE 1 away (pos11), GOF 4 away (pos14)


def test_other_gene_never_counts():
    enc = neighbour_encoding(np.array([6]), np.array([0, 1, 2, 3, 4, 5, 7]), GENE, POS, Y, loo=False)
    assert np.isclose(enc[0, 3], np.log1p(1))  # only row 7 of gene B within 5 residues


def test_loo_excludes_self_and_ignores_own_label():
    idx = np.arange(len(Y))
    a = neighbour_encoding(idx, idx, GENE, POS, Y, loo=True)
    y2 = Y.copy(); y2[0], y2[6] = Y[6], Y[0]  # swap with a row of another gene: class prior unchanged, row 0's neighbours unchanged
    b = neighbour_encoding(idx, idx, GENE, POS, y2, loo=True)
    assert np.allclose(a[0], b[0])  # row 0's own label does not enter its own encoding
    assert not np.allclose(a[1], b[1])  # but it does enter its same-gene neighbours' encodings


def test_test_rows_never_use_test_labels():
    ti, te = np.array([0, 1, 2, 3]), np.array([4, 5, 6, 7])
    a = neighbour_encoding(te, ti, GENE, POS, Y, loo=False)
    y2 = Y.copy(); y2[te] = (y2[te] + 1) % 3  # scramble every test label
    b = neighbour_encoding(te, ti, GENE, POS, y2, loo=False)
    assert np.allclose(a, b)


def test_add_neighbour_encoding_shapes():
    X = np.random.RandomState(0).randn(len(Y), 4)
    Xtr, Xte = add_neighbour_encoding(X, np.array([0, 1, 2, 3, 4]), np.array([5, 6, 7]), GENE, POS, Y)
    assert Xtr.shape == (5, 11) and Xte.shape == (3, 11) and np.isfinite(Xtr).all() and np.isfinite(Xte).all()
