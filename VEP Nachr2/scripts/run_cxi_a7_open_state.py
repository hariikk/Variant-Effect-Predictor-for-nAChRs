"""Run CXI: conformational-state-aware 3-D block for CHRNA7 (the largest subunit, 228 rows). Distances from the open-state structure 7KOX (chain A) replace / join the closed-state 7EKT distances.
Arms on top of seq: nl10 (closed, reference) | open (a7 rows use 7KOX) | min (a7 rows use min(closed, open)) | both (closed block + extra open block, a7 rows only).
python scripts/run_cxi_a7_open_state.py n_jobs seed0 seed1"""
import sys, json, warnings
from joblib import Parallel, delayed
from exp_common_plus import *
from vep_nachr2.features import structural as S
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
from vep_nachr2.features.spatial_encoding import spatial_encoding
df, X, y, is_new = load_plus("plus3"); gene = df.subunit.values; pos = df.position.values.astype(float); D3 = np.load(RESULTS_DIR / "d3_plus3.npy")
a7 = np.where(gene == "CHRNA7")[0]
r = S._load_pdb_resources("7KOX"); chain = r["structure"][0]["A"]; amap = S._build_alignment_map(load_reference_sequence("CHRNA7"), chain, "A")
idx, pts = [], []
for i in a7:
    rid = amap.get(int(pos[i]))
    if rid is not None and rid in chain:
        res = chain[rid]; a = res["CB"] if "CB" in res else (res["CA"] if "CA" in res else None)
        if a is not None: idx.append(i); pts.append(a.coord)
print("a7 rows with open-state coordinates:", len(idx), "of", len(a7), "(closed-state:", int(np.isfinite(D3[a7][:, a7]).any(1).sum()), ")")
DO = np.full_like(D3, np.nan); C = np.stack(pts); DO[np.ix_(idx, idx)] = np.linalg.norm(C[:, None] - C[None], axis=2)
DOPEN = np.where(gene[:, None] == "CHRNA7", DO, D3); DOPEN = np.where((gene[:, None] == "CHRNA7") & (gene[None, :] == "CHRNA7"), DO, D3)
DMIN = D3.copy(); m = np.ix_(a7, a7); DMIN[m] = np.fmin(D3[m], DO[m])
def mk(arm):
    def f(tr, te):
        A = [X[tr], neighbour_encoding(tr, tr, gene, pos, y, loo=True)]; B = [X[te], neighbour_encoding(te, tr, gene, pos, y, loo=False)]
        Dm = {"nl10": D3, "open": DOPEN, "min": DMIN, "both": D3}[arm]
        A.append(spatial_encoding(tr, tr, Dm, pos, y, loo=True)); B.append(spatial_encoding(te, tr, Dm, pos, y, loo=False))
        if arm == "both": A.append(spatial_encoding(tr, tr, DOPEN, pos, y, loo=True)); B.append(spatial_encoding(te, tr, DOPEN, pos, y, loo=False))
        return np.hstack(A), np.hstack(B)
    return f
nj, S0, S1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); res = {}
for mn in ("ET", "RF", "CB"):
    for arm in ("nl10", "open", "min", "both"):
        res[f"{mn}|{arm}"] = Parallel(n_jobs=nj)(delayed(lambda s: cv_seed(mn, X, y, s, None, mk(arm)))(s) for s in range(S0, S1))
        print(f"{mn} {arm}: " + compare(arm, res[f"{mn}|nl10"], res[f"{mn}|{arm}"]), flush=True)
(RESULTS_DIR / f"a7_open_s{S0}.json").write_text(json.dumps(res))
