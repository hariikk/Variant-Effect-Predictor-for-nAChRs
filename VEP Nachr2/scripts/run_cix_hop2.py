"""Run CIX: two-hop neighbour encoding. Graph: same-subunit variants are adjacent if within 5 residues in sequence OR (more than 5 apart but <=10 A in 3-D).
Block 'hop2' = class fractions (+ log count) among TRAINING variants reachable in exactly two steps (not adjacent, not the query itself); 4 columns.
Added on top of seq + nl10.   python scripts/run_cix_hop2.py n_jobs seed0 seed1"""
import sys, json
from joblib import Parallel, delayed
from exp_common_plus import *
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
from vep_nachr2.features.spatial_encoding import spatial_encoding
df, X, y, is_new = load_plus("plus3"); gene = df.subunit.values; pos = df.position.values.astype(float); D3 = np.load(RESULTS_DIR / "d3_plus3.npy")
SAME = gene[:, None] == gene[None, :]; DP = np.abs(pos[:, None] - pos[None, :])
def adj(R):
    A = SAME & ((DP <= 5) | (np.nan_to_num(D3, nan=1e9) <= R)); np.fill_diagonal(A, False); return A.astype(np.float32)
def hop2(q, t, loo, A, alpha=3.0):
    yt = y[t]; prior = np.bincount(yt, minlength=3) / len(t); oh = np.stack([(yt == c) for c in range(3)], 0).astype(np.float32)
    At = A[np.ix_(t, t)]; Aq = A[np.ix_(q, t)]
    P = Aq @ At                                   # paths q -> j -> k, j,k in training
    elig = (P > 0) & (Aq == 0)
    if loo: elig &= q[:, None] != t[None, :]       # never the query itself (q in train)
    cnt = np.stack([(elig * oh[c][None]).sum(1) for c in range(3)], 1).astype(float); n = cnt.sum(1, keepdims=True)
    return np.hstack([(cnt + alpha * prior) / (n + alpha), np.log1p(n)])
def mk(arm, A):
    def f(tr, te):
        a = [X[tr], neighbour_encoding(tr, tr, gene, pos, y, loo=True), spatial_encoding(tr, tr, D3, pos, y, loo=True)]
        b = [X[te], neighbour_encoding(te, tr, gene, pos, y, loo=False), spatial_encoding(te, tr, D3, pos, y, loo=False)]
        if arm == "hop2": a.append(hop2(tr, tr, True, A)); b.append(hop2(te, tr, False, A))
        return np.hstack(a), np.hstack(b)
    return f
nj, S0, S1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); A = adj(10.0); res = {}
for mn in ("ET", "RF", "CB"):
    for arm in ("ref", "hop2"):
        res[f"{mn}|{arm}"] = Parallel(n_jobs=nj)(delayed(lambda s: cv_seed(mn, X, y, s, None, mk(arm, A)))(s) for s in range(S0, S1))
    print(f"{mn} hop2 vs seq+nl10: " + compare("hop2", res[f"{mn}|ref"], res[f"{mn}|hop2"]) + f"  [ref {np.mean(res[f'{mn}|ref'],0)[0]:.4f}]", flush=True)
(RESULTS_DIR / f"hop2_s{S0}.json").write_text(json.dumps(res))
