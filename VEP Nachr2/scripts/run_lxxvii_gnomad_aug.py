"""Run LXXVII: gnomAD common missense variants as weak 'No net effect' TRAINING-ONLY rows (never tested). Standard 5-fold CV on plus 910, ET/RF/CB, 10 seeds.
Arms: AF>=1e-4 (206 rows) at weights 1.0 / 0.3 ; AF>=1e-5 (1433 rows) at weight 0.1 / 0.03.   python scripts/run_lxxvii_gnomad_aug.py"""
import json
from joblib import Parallel, delayed
from exp_common_plus import *
df, X, y, is_new = load_plus(); G = np.load(RESULTS_DIR / "gnomad_aug.npz", allow_pickle=True); Xg, af = G["X"], G["af"]
def arm(thr, w): m = af >= thr; return (Xg[m], np.ones(int(m.sum()), int), np.full(int(m.sum()), w))
ARMS = {"base": None, "AF>=1e-4 w1.0": arm(1e-4, 1.0), "AF>=1e-4 w0.3": arm(1e-4, 0.3), "AF>=1e-5 w0.1": arm(1e-5, 0.1), "AF>=1e-5 w0.03": arm(1e-5, 0.03)}
res = {}
for mn in ("ET", "RF", "CB"):
    for nm, a in ARMS.items():
        res[f"{mn}|{nm}"] = Parallel(n_jobs=10)(delayed(cv_seed)(mn, X, y, s, a, None, None) for s in range(10))
        b = res[f"{mn}|base"]
        print(compare(f"{mn} {nm}", b, res[f"{mn}|{nm}"]) if nm != "base" else f"{mn} base: macro {np.mean(b,0)[0]:.4f} micro {np.mean(b,0)[1]:.4f}", flush=True)
(RESULTS_DIR / "gnomad_aug.json").write_text(json.dumps(res))
