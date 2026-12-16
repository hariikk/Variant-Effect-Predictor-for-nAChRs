"""Idea 5: chemistry-matched neighbours.  A labelled training variant counts as a neighbour as in Runs 54/66 (same subunit, within
+-5 residues, or within 10 A in 3-D and > 5 residues apart) but its vote is weighted by how similar its *change of chemistry* is to the
query's (same direction of hydrophobicity / volume / charge / polarity change).  Variant (b) looks at the same aligned position
(alpha7 frame, |dU| <= 1) in OTHER subunits, weighted the same way.  Labels come only from training rows; leave-one-out excludes the row itself.
python scripts/run_cxxiv_chem_neighbours.py [n_seeds]"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from screen_arms import *
U = universal_pos(df)
Z = np.c_[[X[:, COL[k]] for k in ("diff_hydrophobicity", "diff_volume", "diff_charge", "diff_polarity", "blosum_normalized")]].T
Z = (Z - Z.mean(0)) / Z.std(0)
D2 = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(2)
same_gene = gene[:, None] == gene[None, :]
dpos = np.abs(pos[:, None] - pos[None, :])
M_seq = same_gene & (dpos <= 5)
M_3d = same_gene & (dpos > 5) & (np.nan_to_num(D3, nan=99) <= 10)
M_loc = M_seq | M_3d
M_hom = (~same_gene) & (np.abs(U[:, None] - U[None, :]) <= 1.0)
def make_block(M, sigma, alpha=1.0):
    W = M * np.exp(-D2 / (2 * sigma ** 2 * Z.shape[1]))
    def f(q, t, loo):
        sub = W[np.ix_(q, t)].copy()
        if loo: sub[q[:, None] == t[None, :]] = 0.0
        yt = np.eye(3)[y[t]]; cw = sub @ yt; tot = cw.sum(1, keepdims=True); prior = yt.mean(0)
        best = np.stack([np.where(yt[:, c][None, :] > 0, sub, 0).max(1) for c in range(3)], 1)
        return np.hstack([(cw + alpha * prior) / (tot + alpha), np.log1p(tot), best])
    return f
ARMS = {"ref": {},
        "+ chem-matched local neighbours (sigma 1)": {"nb": [make_block(M_loc, 1.0)]},
        "+ chem-matched local neighbours (sigma 0.5)": {"nb": [make_block(M_loc, 0.5)]},
        "+ chem-matched local neighbours (sigma 2)": {"nb": [make_block(M_loc, 2.0)]},
        "+ chem-matched same-site, other subunits (sigma 1)": {"nb": [make_block(M_hom, 1.0)]},
        "+ chem-matched same-site, other subunits (sigma 0.5)": {"nb": [make_block(M_hom, 0.5)]},
        "+ both (sigma 1)": {"nb": [make_block(M_loc, 1.0), make_block(M_hom, 1.0)]},
        "+ local, sequence only (sigma 1)": {"nb": [make_block(M_seq, 1.0)]},
        "+ local, 3-D only (sigma 1)": {"nb": [make_block(M_3d, 1.0)]}}
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    print("candidate pairs per row (mean): local", M_loc.sum(1).mean().round(1), "| homologous-site", M_hom.sum(1).mean().round(1))
    run_arms(ARMS, list(range(n)), str(RESULTS_DIR / "chem_neighbours_s0.json"))
