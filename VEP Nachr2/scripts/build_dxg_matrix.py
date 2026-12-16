"""Cross-gene 3D distance matrices in the CHRNA7 frame (7EKT): each variant -> universal (CHRNA7) position -> C-beta of that residue.
D_mono: within chain A.  D_pent: min over the 5 chains (homopentamer interface-aware).  NaN if residue unmapped."""
import warnings; warnings.filterwarnings("ignore")
from exp_common_plus import *
from vep_nachr2.features import structural as S
df, X, y, is_new = load_plus("plus3"); U = universal_pos(df); Ui = np.rint(U).astype(float)
r = S._load_pdb_resources("7EKT"); model = r["structure"][0]; chains = [c.id for c in model]; print("chains", chains)
amap = S._build_alignment_map(load_reference_sequence("CHRNA7"), model["A"], "A")
def cb(ch, rid):
    res = model[ch][rid]; a = res["CB"] if "CB" in res else (res["CA"] if "CA" in res else None); return None if a is None else a.coord
n = len(df); P = np.full((n, len(chains), 3), np.nan); ok = 0
for i in range(n):
    if not np.isfinite(Ui[i]): continue
    rid = amap.get(int(Ui[i]))
    if rid is None: continue
    for k, ch in enumerate(chains):
        try:
            if rid in model[ch]:
                c = cb(ch, rid)
                if c is not None: P[i, k] = c
        except KeyError: pass
    ok += int(np.isfinite(P[i, 0, 0]))
print("variants mapped to alpha7 chain A:", ok, "of", n)
dist = lambda A, B: np.linalg.norm(A[:, None] - B[None], axis=2)
Dm = dist(P[:, 0], P[:, 0]); Dp = np.nanmin(np.stack([dist(P[:, 0], P[:, k]) for k in range(len(chains))]), 0)
np.save(RESULTS_DIR / "dxg_mono_plus3.npy", Dm); np.save(RESULTS_DIR / "dxg_pent_plus3.npy", Dp); np.save(RESULTS_DIR / "universal_pos_plus3.npy", U)
print("finite mono", np.isfinite(Dm).mean(), "pent", np.isfinite(Dp).mean())
