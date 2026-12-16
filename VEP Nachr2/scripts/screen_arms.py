"""Shared screen for 'does extra feature block X help the final model?'  (standard stratified 5-fold CV, v3 table).
Reference = 82 base features + sequence-window block + 3-D block, ExtraTrees 500 trees, leaf 2.
An arm may (a) append fixed columns ('add', known before prediction, no labels) and/or (b) append in-fold target
encodings ('te': list of per-row string keys; computed inside every training fold; training rows get inner out-of-fold encodings,
smoothed towards the fold class prior) -- no label of a test row is ever used."""
import sys, warnings, json; warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from exp_common_plus import *
from joblib import Parallel, delayed
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
from vep_nachr2.features.spatial_encoding import spatial_encoding

df, X, y, _ = load_plus("plus3")
gene = df.subunit.values; pos = df.position.values.astype(float); D3 = np.load(RESULTS_DIR / "d3_plus3.npy")
NAMES = json.load(open(RESULTS_DIR / "plus3_feature_names.json")); COL = {n: i for i, n in enumerate(NAMES)}

def te_block(q, t, key, loo, alpha=5.0):
    """Smoothed class fractions + log1p(count) of training rows sharing `key` (key may be a string array)."""
    yt = y[t]; prior = np.bincount(yt, minlength=3) / len(t)
    same = key[q][:, None] == key[t][None, :]
    if loo: same &= (q[:, None] != t[None, :])
    cnt = np.stack([(same & (yt == c)[None, :]).sum(1) for c in range(3)], 1).astype(float); n = cnt.sum(1, keepdims=True)
    return np.hstack([(cnt + alpha * prior) / (n + alpha), np.log1p(n)])

def te_oof(tr, key, seed, k=5, alpha=5.0):
    """Training-row encoding from INNER out-of-fold splits (leave-one-out would let the trees decode a row's own label
    from the shared-group counts: with big groups the encoded fraction moves opposite to the row's own label)."""
    out = np.zeros((len(tr), 4))
    for itr, ite in StratifiedKFold(k, shuffle=True, random_state=1000 + seed).split(tr, y[tr]):
        out[ite] = te_block(tr[ite], tr[itr], key, False, alpha)
    return out

def hier_block(q, t, keys, alpha=3.0):
    """Hierarchical back-off encoding. keys = [coarse, ..., fine] string arrays; each level's class fractions are the
    training-row counts shrunk (alpha pseudo-rows) towards the next-coarser level; level 0 shrinks to the fold prior.
    Returns fractions at the finest level (3), the one-level-up fractions (3) and log1p(n) at the finest level."""
    yt = y[t]; prev = np.tile(np.bincount(yt, minlength=3) / len(t), (len(q), 1)); outs = []
    for key in keys:
        same = key[q][:, None] == key[t][None, :]
        cnt = np.stack([(same & (yt == c)[None, :]).sum(1) for c in range(3)], 1).astype(float); n = cnt.sum(1, keepdims=True)
        outs.append((prev, (cnt + alpha * prev) / (n + alpha), n)); prev = outs[-1][1]
    return np.hstack([outs[-1][1], outs[-1][0], np.log1p(outs[-1][2])])

def hier_oof(tr, keys, seed, k=5, alpha=3.0):
    out = np.zeros((len(tr), 7))
    for itr, ite in StratifiedKFold(k, shuffle=True, random_state=2000 + seed).split(tr, y[tr]):
        out[ite] = hier_block(tr[ite], tr[itr], keys, alpha)
    return out

def _run(arm, a, s, model="ET"):
    Xb = X
    if "drop" in a: Xb = X[:, [i for i in range(X.shape[1]) if i not in a["drop"]]]
    if "add" in a: Xb = np.hstack([Xb, a["add"]])
    yp = np.zeros(len(y), int)
    for tr, ts in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        A = [Xb[tr], neighbour_encoding(tr, tr, gene, pos, y, loo=True), spatial_encoding(tr, tr, D3, pos, y, loo=True)]
        B = [Xb[ts], neighbour_encoding(ts, tr, gene, pos, y, loo=False), spatial_encoding(ts, tr, D3, pos, y, loo=False)]
        for k in a.get("te", []): A.append(te_oof(tr, k, s)); B.append(te_block(ts, tr, k, False))
        for f in a.get("nb", []): A.append(f(tr, tr, True)); B.append(f(ts, tr, False))
        for ks in a.get("hier", []): A.append(hier_oof(tr, ks, s)); B.append(hier_block(ts, tr, ks))
        m = ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=s).fit(np.hstack(A), y[tr])
        yp[ts] = m.predict(np.hstack(B))
    return arm, s, sc(y, yp)

def run_arms(ARMS, seeds, out_json, jobs=12):
    arms = list(ARMS); res = Parallel(n_jobs=jobs)(delayed(_run)(a, ARMS[a], s) for a in arms for s in seeds)
    R = {a: np.array([r for aa, s, r in res if aa == a]) for a in arms}
    json.dump({a: R[a].tolist() for a in arms}, open(out_json, "w"))
    lines = ["| arm | macro-F1 | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | d macro | p-value |", "|---|---|---|---|---|---|---|---|---|"]
    for a in arms:
        r = R[a]; b = R["ref"]; d = r[:, 0].mean() - b[:, 0].mean()
        p = "" if a == "ref" else f"{paired_greater(r[:,0], b[:,0])[1]:.3f}"
        lines.append(f"| {a} | {r[:,0].mean():.4f} | {r[:,1].mean():.4f} | {r[:,1].mean():.4f} | {r[:,3].mean():.3f} | {r[:,2].mean():.3f} | {r[:,4].mean():.3f} | {'' if a=='ref' else f'{d:+.4f}'} | {p} |")
    print("\n".join(lines)); return R
