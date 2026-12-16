"""Run CV: robustness of the non-local 3D neighbour encoding (nl10).
(a) within-gene label shuffle (ET, 12 reps): seq vs seq+nl10 -- expect no gain.
(b) cross-paper only: neighbours sharing any PMID with the query are excluded from BOTH blocks (ET/RF/CB, seeds 0-9).
python scripts/run_cv_spatial_checks.py [n_jobs]"""
import sys, json
from joblib import Parallel, delayed
from exp_common_plus import *
df, X, y0, is_new = load_plus("plus3"); gene = df.subunit.values; pos = df.position.values.astype(float)
D3 = np.load(RESULTS_DIR / "d3_plus3.npy"); DP = np.abs(pos[:, None] - pos[None, :])
toks = [set(t.strip() for t in str(p).replace(",", ";").split(";") if t.strip()) for p in df.pmid]
share = np.array([[bool(a & b) for b in toks] for a in toks])
def seq_enc(q, t, y, loo, xp, r=5, alpha=3.0, maxd=50.0):
    prior = np.bincount(y[t], minlength=3) / len(t); oh = np.stack([(y[t] == c) for c in range(3)], 0)
    same = gene[q][:, None] == gene[t][None, :]
    if loo: same &= q[:, None] != t[None, :]
    if xp: same &= ~share[np.ix_(q, t)]
    d = np.abs(pos[q][:, None] - pos[t][None, :]); near = same & (d <= r)
    cnt = np.stack([(near & oh[c][None]).sum(1) for c in range(3)], 1).astype(float); n = cnt.sum(1, keepdims=True)
    out = [(cnt + alpha * prior) / (n + alpha), np.log1p(n)]
    for c in range(3): out.append(np.minimum(np.where(same & oh[c][None], d, np.inf).min(1), maxd)[:, None])
    return np.hstack(out)
def sp_enc(q, t, y, loo, xp, R=10.0, alpha=3.0, maxd=30.0):
    prior = np.bincount(y[t], minlength=3) / len(t); oh = np.stack([(y[t] == c) for c in range(3)], 0)
    d = D3[np.ix_(q, t)]; ok = np.isfinite(d) & (DP[np.ix_(q, t)] > 5)
    if loo: ok &= q[:, None] != t[None, :]
    if xp: ok &= ~share[np.ix_(q, t)]
    near = ok & (d <= R)
    cnt = np.stack([(near & oh[c][None]).sum(1) for c in range(3)], 1).astype(float); n = cnt.sum(1, keepdims=True)
    out = [(cnt + alpha * prior) / (n + alpha), np.log1p(n)]
    for c in range(3): out.append(np.minimum(np.where(ok & oh[c][None], d, np.inf).min(1), maxd)[:, None])
    return np.hstack(out)
def mk(y, arm, xp):
    def f(tr, te):
        A = [X[tr], seq_enc(tr, tr, y, True, xp)]; B = [X[te], seq_enc(te, tr, y, False, xp)]
        if arm == "seq+sp": A.append(sp_enc(tr, tr, y, True, xp)); B.append(sp_enc(te, tr, y, False, xp))
        return np.hstack(A), np.hstack(B)
    return f
def shuffled(rep, arm):
    rng = np.random.RandomState(1000 + rep); yy = y0.copy()
    for g in set(gene): i = np.where(gene == g)[0]; yy[i] = rng.permutation(yy[i])
    yp = np.zeros(len(yy), int)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(X, yy):
        Xtr, Xte = mk(yy, arm, False)(tr, te); yp[te] = MODELS["ET"](rep).fit(Xtr, yy[tr]).predict(Xte)
    return f1_score(yy, yp, average="macro")
nj = int(sys.argv[1]) if len(sys.argv) > 1 else 6; res = {}
sh = {a: np.array(Parallel(n_jobs=nj)(delayed(shuffled)(r, a) for r in range(12))) for a in ("seq", "seq+sp")}
from vep_nachr2.stats import paired_greater
print(f"(a) shuffled-in-gene ET: seq {sh['seq'].mean():.4f}  seq+sp {sh['seq+sp'].mean():.4f}  diff {(sh['seq+sp']-sh['seq']).mean():+.4f} p {paired_greater(sh['seq+sp'], sh['seq'])[1]:.3f}", flush=True)
res["shuffle"] = {k: v.tolist() for k, v in sh.items()}
for mn in ("ET", "RF", "CB"):
    for arm in ("seq", "seq+sp"):
        res[f"{mn}|xp|{arm}"] = Parallel(n_jobs=nj)(delayed(lambda s: cv_seed(mn, X, y0, s, None, mk(y0, arm, True)))(s) for s in range(10))
    print(f"(b) cross-paper only {mn}: " + compare("seq+sp vs seq", res[f"{mn}|xp|seq"], res[f"{mn}|xp|seq+sp"]) + f"   [seq alone {np.mean(res[f'{mn}|xp|seq'],0)[0]:.4f}]", flush=True)
(RESULTS_DIR / "spatial_checks.json").write_text(json.dumps(res))
