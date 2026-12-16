"""Run XCVI: coarser neighbourhood scales and an explicit gene-level prior on top of the Run 54 encoding (same-gene class fractions within +-5 + nearest-distance per class).
 geneprior: smoothed class fractions of ALL training rows of the same gene (leave-one-out for training rows) + log1p(count)
 r20/r50  : same-gene class fractions within +-20 / +-50 residues (+ log1p count)
 mtprior  : class fractions of training rows (same gene) with the same substituted amino acid (LOO)
Fixed ET / RF / CB, standard 5-fold CV, v3 table, 10 seeds.   python scripts/run_xcvi_enc_scales.py [n_jobs]"""
import sys, json
from joblib import Parallel, delayed
from exp_common_plus import *
df, X, y, is_new = load_plus("plus3"); gene = df.subunit.values; pos = df.position.values.astype(float); mt = df.variant_aa.values
def frac(ti, M, alpha=3.0):
    prior = np.bincount(y[ti], minlength=3) / len(ti); cnt = np.stack([(M & (y[ti][None, :] == c)).sum(1) for c in range(3)], 1).astype(float); n = cnt.sum(1, keepdims=True)
    return np.hstack([(cnt + alpha * prior) / (n + alpha), np.log1p(n)])
def blocks(qi, ti, loo):
    S = gene[qi][:, None] == gene[ti][None, :]
    if loo: S = S & (qi[:, None] != ti[None, :])
    d = np.abs(pos[qi][:, None] - pos[ti][None, :]); Y = [(y[ti] == c)[None, :] for c in range(3)]; prior = np.bincount(y[ti], minlength=3) / len(ti); b = {}
    D = S & (d <= 5); cnt = np.stack([(D & Y[c]).sum(1) for c in range(3)], 1).astype(float); nn = cnt.sum(1, keepdims=True)
    b["base"] = np.hstack([(cnt + 3 * prior) / (nn + 3), np.log1p(nn)] + [np.minimum(np.where(S & Y[c], d, np.inf).min(1), 50)[:, None] for c in range(3)])
    b["geneprior"] = frac(ti, S, 5.0); b["r20"] = frac(ti, S & (d <= 20)); b["r50"] = frac(ti, S & (d <= 50)); b["mtprior"] = frac(ti, S & (mt[qi][:, None] == mt[ti][None, :]))
    return b
def mk(extras):
    def f(a, b):
        Ba, Bb = blocks(a, a, True), blocks(b, a, False)
        return np.hstack([X[a], Ba["base"]] + [Ba[e] for e in extras]), np.hstack([X[b], Bb["base"]] + [Bb[e] for e in extras])
    return f
ARMS = {"enc": mk([]), "enc+gene prior": mk(["geneprior"]), "enc+r20": mk(["r20"]), "enc+r50": mk(["r50"]), "enc+substituted-aa prior": mk(["mtprior"]), "enc+gene prior+r20": mk(["geneprior", "r20"])}
nj = int(sys.argv[1]) if len(sys.argv) > 1 else 6; res = {}
for mn in ("ET", "RF", "CB"):
    for nm, fn in ARMS.items():
        res[f"{mn}|{nm}"] = Parallel(n_jobs=nj)(delayed(cv_seed)(mn, X, y, s, None, fn) for s in range(10))
        ref = res.get(f"{mn}|enc"); print(f"{mn} {nm}: macro {np.mean(res[f'{mn}|{nm}'],0)[0]:.4f} micro {np.mean(res[f'{mn}|{nm}'],0)[1]:.4f}" + ("" if nm == "enc" else "  | " + compare("vs enc", ref, res[f"{mn}|{nm}"])), flush=True)
(RESULTS_DIR / "enc_scales.json").write_text(json.dumps(res))
