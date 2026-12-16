import numpy as np, pandas as pd
from vep_nachr2.features.provenance import provenance_columns, COLUMNS


def test_hand_cases():
    t = ["TEVC", "Patch-clamp", "Single-channel recording (kinetic analysis)", "Whole-cell patch clamp; TEVC", "Alpha-bgt binding", None]
    p = [None, "CMS", np.nan, "ADNFLE", "none", ""]
    out = provenance_columns(t, p)
    assert out.shape == (6, len(COLUMNS))
    assert out[:, :4].sum(1).tolist() == [1] * 6                       # exactly one assay class per row
    assert out[0].tolist() == [1, 0, 0, 0, 0]
    assert out[1].tolist() == [0, 1, 0, 0, 1]
    assert out[3].tolist() == [0, 0, 0, 1, 1]
    assert out[4].tolist() == [0, 0, 1, 0, 0] and out[5].tolist() == [0, 0, 1, 0, 0]


def test_matches_screen_on_real_table():
    import sys; sys.path.insert(0, "scripts")
    from exp_common_plus import load_plus
    df, _, _, _ = load_plus("plus3")
    out = provenance_columns(df.technique, df.pathology)
    assert out.shape == (len(df), 5) and int(out[:, 4].sum()) == 239 and out[:, :4].sum(0).tolist() == [521.0, 364.0, 33.0, 25.0]
