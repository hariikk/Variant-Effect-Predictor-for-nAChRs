"""Run LI: post-hoc class-weight (decision-threshold) tuning for macro-F1 (nested, leak-free).
For each outer fold: out-of-fold probabilities on the TRAINING rows (inner grouped/stratified 3-fold) pick per-class
multipliers (NNE, GOF; LOF=1) that maximise macro-F1; they are applied to the untouched test fold.
Fixed RF (300 trees, balanced_subsample) so only the decision rule changes. Modes: paper, standard, subunit(gene-grouped).
python scripts/run_li_decision_weights.py --n-seeds 10 [--models rf]"""
import sys, json, warnings, argparse
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
from itertools import product
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import vep_nachr2.data.loader as L
from vep_nachr2.stats import paired_greater
ap = argparse.ArgumentParser(); ap.add_argument("--n-seeds", type=int, default=10); ap.add_argument("--njobs", type=int, default=4)
ap.add_argument("--modes", nargs="+", default=["paper", "standard", "subunit"]); ap.add_argument("--model", default="rf")
a = ap.parse_args()
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="final_mapped.xlsx")); df = df.reset_index(drop=True)
X = np.load(ROOT / "results" / "paper_cv" / "features.npz")["X_dd"]
y = df.effect.map({"LOF": 0, "No net effect": 1, "GOF": 2}).values
G = {"paper": L.make_paper_group_key(df), "subunit": L.make_subunit_group_key(df)}
grid = [0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
def mk(s):
    if a.model == "rf":
        return RandomForestClassifier(300, class_weight="balanced_subsample", n_jobs=a.njobs, random_state=s)
    from catboost import CatBoostClassifier
    return CatBoostClassifier(iterations=300, depth=6, learning_rate=0.05, auto_class_weights="Balanced", verbose=0, random_seed=s, thread_count=a.njobs)
def best_w(P, yy):
    best, bw = -1, np.ones(3)
    for wn, wg in product(grid, grid):
        w = np.array([1.0, wn, wg]); f = f1_score(yy, (P * w).argmax(1), average="macro")
        if f > best: best, bw = f, w
    return bw
res = {}
for mode in a.modes:
    rows = []
    for s in range(a.n_seeds):
        if mode == "standard": outer = list(StratifiedKFold(5, shuffle=True, random_state=s).split(X, y))
        else: outer = list(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, G[mode]))
        yt, p0, p1 = [], [], []
        for tr, te in outer:
            if mode == "standard": inner = list(StratifiedKFold(3, shuffle=True, random_state=s).split(X[tr], y[tr]))
            else: inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=s).split(X[tr], y[tr], G[mode][tr]))
            P = np.zeros((len(tr), 3))
            for i1, i2 in inner: P[i2] = mk(s).fit(X[tr][i1], y[tr][i1]).predict_proba(X[tr][i2])
            w = best_w(P, y[tr]); Pt = mk(s).fit(X[tr], y[tr]).predict_proba(X[te])
            yt += list(y[te]); p0 += list(Pt.argmax(1)); p1 += list((Pt * w).argmax(1))
        rows.append(dict(seed=s, base=f1_score(yt, p0, average="macro"), tuned=f1_score(yt, p1, average="macro"),
                         base_micro=f1_score(yt, p0, average="micro"), tuned_micro=f1_score(yt, p1, average="micro"),
                         **{f"b_{n}": v for n, v in zip(["LOF", "NNE", "GOF"], f1_score(yt, p0, average=None))},
                         **{f"t_{n}": v for n, v in zip(["LOF", "NNE", "GOF"], f1_score(yt, p1, average=None))}))
        print(mode, s, round(rows[-1]["base"], 4), round(rows[-1]["tuned"], 4), flush=True)
    r = pd.DataFrame(rows); _, p = paired_greater(r.tuned.values, r.base.values)
    res[mode] = dict(base=r.base.mean(), tuned=r.tuned.mean(), delta=r.tuned.mean() - r.base.mean(), p=p,
                     base_micro=r.base_micro.mean(), tuned_micro=r.tuned_micro.mean(),
                     **{c: r[c].mean() for c in r.columns if c[:2] in ("b_", "t_")}, per_seed=r.to_dict("list"))
    print(mode, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[mode].items() if k != "per_seed"}, flush=True)
out = ROOT / "results" / f"decision_weights_{a.model}.json"; out.write_text(json.dumps(res, indent=1)); print("saved", out)
