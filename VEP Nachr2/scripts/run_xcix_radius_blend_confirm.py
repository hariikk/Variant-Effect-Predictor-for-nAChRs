"""Run XCIX: confirm the multi-radius blend (mean of class probabilities of models trained with the encoding at different window radii) on FRESH seeds 10-19, several radius sets, and on the original 763 rows.
Standard 5-fold CV, v3 table.   python scripts/run_xcix_radius_blend_confirm.py [n_jobs]"""
import sys, json
from joblib import Parallel, delayed
from exp_common_plus import *
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
df, X, y, is_new = load_plus("plus3"); gene = df.subunit.values; pos = df.position.values.astype(float)
SETS = {"r5 only": (5,), "r3,5,8": (3, 5, 8), "r2,4,6,8,10": (2, 4, 6, 8, 10), "r3,5,8,12,20": (3, 5, 8, 12, 20), "r1,3,5,8,12,20": (1, 3, 5, 8, 12, 20)}
ALL = sorted({r for v in SETS.values() for r in v})
def seed_run(mn, s, idx):
    P = {r: np.zeros((len(idx), 3)) for r in ALL}
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(idx, y[idx]):
        tri, tei = idx[tr], idx[te]
        for r in ALL:
            a = np.hstack([X[tri], neighbour_encoding(tri, tri, gene, pos, y, loo=True, radius=r)]); b = np.hstack([X[tei], neighbour_encoding(tei, tri, gene, pos, y, loo=False, radius=r)])
            P[r][te] = MODELS[mn](s).fit(a, y[tri]).predict_proba(b)
    return {k: sc(y[idx], (sum(P[r] for r in v) / len(v)).argmax(1)) for k, v in SETS.items()}
nj = int(sys.argv[1]) if len(sys.argv) > 1 else 6; res = {}
for dn, idx in (("v3 943", np.arange(len(y))), ("orig 763", np.where(~is_new)[0])):
    for mn in ("ET", "RF", "CB"):
        out = Parallel(n_jobs=nj)(delayed(seed_run)(mn, s, idx) for s in range(10, 20))
        for k in SETS: res[f"{dn}|{mn}|{k}"] = [o[k] for o in out]
        for k in SETS: print(f"{dn} {mn} {k}: macro {np.mean(res[f'{dn}|{mn}|{k}'],0)[0]:.4f} micro {np.mean(res[f'{dn}|{mn}|{k}'],0)[1]:.4f}" + ("" if k == "r5 only" else "  | " + compare("vs r5", res[f"{dn}|{mn}|r5 only"], res[f"{dn}|{mn}|{k}"])), flush=True)
(RESULTS_DIR / "radius_blend_confirm.json").write_text(json.dumps(res))
