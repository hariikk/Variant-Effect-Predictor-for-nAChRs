"""Run XCIV: richer in-fold neighbour features on top of the Run 54 encoding (same-gene class fractions within +-5 + nearest-distance per class).
Extras (all computed from TRAINING labels only, leave-one-out for training rows):
 twin   : labels of the same variant (gene, position, wt, mt) seen in another species
 spec   : neighbour class fractions split by same-species / other-species
 mtcls  : fractions among neighbours (+-8) whose substituted amino acid is in the same chemical class as the query's
 helix  : fractions among neighbours at helix-periodic offsets (3, 4, 7) and strand-periodic (2)
 pos0   : fractions among other substitutions at the very same position
Fixed ET / RF / CB, standard 5-fold CV, v3 table, 10 seeds.   python scripts/run_xciv_enc_extras.py [n_jobs]"""
import sys, json
from joblib import Parallel, delayed
from exp_common_plus import *
df, X, y, is_new = load_plus("plus3"); gene = df.subunit.values; pos = df.position.values.astype(float); sp = df.species.values
CL = {**{a: 0 for a in "AVILM"}, **{a: 1 for a in "FWY"}, **{a: 2 for a in "STNQC"}, **{a: 3 for a in "KRH"}, **{a: 4 for a in "DE"}, **{a: 5 for a in "GP"}}
mtc = np.array([CL[a] for a in df.variant_aa]); wtc = np.array([CL[a] for a in df.wildtype_aa])
wt = df.wildtype_aa.values; mt = df.variant_aa.values
def frac(qi, ti, M, alpha=3.0):
    prior = np.bincount(y[ti], minlength=3) / len(ti); cnt = np.stack([(M & (y[ti][None, :] == c)).sum(1) for c in range(3)], 1).astype(float); n = cnt.sum(1, keepdims=True)
    return np.hstack([(cnt + alpha * prior) / (n + alpha), np.log1p(n)])
def blocks(qi, ti, loo):
    S = gene[qi][:, None] == gene[ti][None, :]
    if loo: S = S & (qi[:, None] != ti[None, :])
    d = np.abs(pos[qi][:, None] - pos[ti][None, :]); Y = [(y[ti] == c)[None, :] for c in range(3)]
    prior = np.bincount(y[ti], minlength=3) / len(ti); b = {}
    D = S & (d <= 5); cnt = np.stack([(D & Y[c]).sum(1) for c in range(3)], 1).astype(float); nn = cnt.sum(1, keepdims=True)
    b["base"] = np.hstack([(cnt + 3 * prior) / (nn + 3), np.log1p(nn)] + [np.minimum(np.where(S & Y[c], d, np.inf).min(1), 50)[:, None] for c in range(3)])
    tw = S & (d == 0) & (wt[qi][:, None] == wt[ti][None, :]) & (mt[qi][:, None] == mt[ti][None, :]) & (sp[qi][:, None] != sp[ti][None, :])
    tc = np.stack([(tw & Y[c]).sum(1) for c in range(3)], 1).astype(float); b["twin"] = np.hstack([tc / np.maximum(tc.sum(1, keepdims=True), 1), (tc.sum(1) > 0)[:, None]])
    same = sp[qi][:, None] == sp[ti][None, :]; b["spec"] = np.hstack([frac(qi, ti, D & same), frac(qi, ti, D & ~same)])
    b["mtcls"] = frac(qi, ti, S & (d <= 8) & (mtc[qi][:, None] == mtc[ti][None, :]))
    b["helix"] = np.hstack([frac(qi, ti, S & np.isin(d, (3, 4, 7))), frac(qi, ti, S & (d == 2))])
    b["pos0"] = frac(qi, ti, S & (d == 0))
    return b
def mk(extras):
    def f(a, b):
        Ba, Bb = blocks(a, a, True), blocks(b, a, False)
        return np.hstack([X[a], Ba["base"]] + [Ba[e] for e in extras]), np.hstack([X[b], Bb["base"]] + [Bb[e] for e in extras])
    return f
ARMS = {"base 82": None, "enc": mk([]), "enc+twin": mk(["twin"]), "enc+species-split": mk(["spec"]), "enc+mt-class": mk(["mtcls"]), "enc+helix": mk(["helix"]), "enc+pos0": mk(["pos0"]), "enc+all extras": mk(["twin", "spec", "mtcls", "helix", "pos0"])}
nj = int(sys.argv[1]) if len(sys.argv) > 1 else 6; res = {}
for mn in ("ET", "RF", "CB"):
    for nm, fn in ARMS.items():
        res[f"{mn}|{nm}"] = Parallel(n_jobs=nj)(delayed(cv_seed)(mn, X, y, s, None, fn) for s in range(10))
        ref = res.get(f"{mn}|enc")
        print(f"{mn} {nm}: macro {np.mean(res[f'{mn}|{nm}'],0)[0]:.4f} micro {np.mean(res[f'{mn}|{nm}'],0)[1]:.4f}" + (f"  | vs enc: {compare('', ref, res[f'{mn}|{nm}'])}" if ref is not None and nm not in ('enc', 'base 82') else ""), flush=True)
(RESULTS_DIR / "enc_extras.json").write_text(json.dumps(res))
