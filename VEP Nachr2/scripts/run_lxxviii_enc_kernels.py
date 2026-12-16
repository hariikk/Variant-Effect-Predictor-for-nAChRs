"""Run LXXVIII: richer positional encodings (same gene): Gaussian-kernel class masses (sigma 2, 4), nearest-labelled-neighbour distance per class, same-mutant-residue neighbours.
Standard 5-fold CV, plus 910, ET/RF/CB, seeds 0-9 then confirm best on 10-19.   python scripts/run_lxxviii_enc_kernels.py"""
import json
from joblib import Parallel, delayed
from exp_common_plus import *
df, X, y, is_new = load_plus(); gene = df.subunit.values; pos = df.position.values.astype(float); mt = df.variant_aa.values
def feats(qi, ti, loo, kind, alpha=3.0):
    prior = np.bincount(y[ti], minlength=3) / len(ti)
    same = gene[qi][:, None] == gene[ti][None, :]
    if loo: same = same & (qi[:, None] != ti[None, :])
    d = np.abs(pos[qi][:, None] - pos[ti][None, :]); out = []
    Y = np.stack([(y[ti] == c) for c in range(3)], 0)
    if kind.startswith("hard"):
        r = float(kind[4:]); D = same & (d <= r)
        cnt = np.stack([(D & Y[c][None, :]).sum(1) for c in range(3)], 1).astype(float); n = cnt.sum(1, keepdims=True); out += [(cnt + alpha * prior) / (n + alpha), np.log1p(n)]
    elif kind.startswith("gauss"):
        for sg in [float(s) for s in kind[5:].split("_")]:
            W = np.exp(-d ** 2 / (2 * sg ** 2)) * same
            m = np.stack([(W * Y[c][None, :]).sum(1) for c in range(3)], 1); n = m.sum(1, keepdims=True); out += [(m + alpha * prior) / (n + alpha), np.log1p(n)]
    elif kind == "nearest":
        for c in range(3):
            dd = np.where(same & Y[c][None, :], d, np.inf).min(1); out.append(np.minimum(dd, 50)[:, None])
    elif kind == "samemut5":
        D = same & (d <= 5) & (mt[qi][:, None] == mt[ti][None, :])
        cnt = np.stack([(D & Y[c][None, :]).sum(1) for c in range(3)], 1).astype(float); n = cnt.sum(1, keepdims=True); out += [(cnt + alpha * prior) / (n + alpha), np.log1p(n)]
    return np.hstack(out)
def mk(*kinds): return lambda a, b: (np.hstack([X[a]] + [feats(a, a, True, k) for k in kinds]), np.hstack([X[b]] + [feats(b, a, False, k) for k in kinds]))
ARMS = {"base": None, "hard5": mk("hard5"), "gauss2": mk("gauss2"), "gauss4": mk("gauss4"), "gauss2_4": mk("gauss2_4"), "nearest": mk("nearest"), "hard5+nearest": mk("hard5", "nearest"),
        "hard5+samemut5": mk("hard5", "samemut5"), "gauss2_4+nearest": mk("gauss2_4", "nearest")}
res = {}
for mn in ("ET", "RF", "CB"):
    for nm, fn in ARMS.items():
        res[f"{mn}|{nm}"] = Parallel(n_jobs=10)(delayed(cv_seed)(mn, X, y, s, None, fn) for s in range(10))
        b = res[f"{mn}|base"]
        print(compare(f"{mn} {nm}", b, res[f"{mn}|{nm}"]) if nm != "base" else f"{mn} base: macro {np.mean(b,0)[0]:.4f} micro {np.mean(b,0)[1]:.4f}", flush=True)
(RESULTS_DIR / "enc_kernels.json").write_text(json.dumps(res))
