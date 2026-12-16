"""Run LII: two-stage (hierarchical) classifier vs flat RF, each with and without nested decision-weight tuning.
Stage 1: NNE vs effect(LOF+GOF); stage 2: LOF vs GOF (trained on effect rows only). P = [(1-p1)(1-p2), p1, (1-p1)p2].
Feature sets: base 82; +ext (deep paralog 7 + ddG 4). Fixed RF (300 trees, balanced_subsample). paper CV.
python scripts/run_lii_hierarchical.py --n-seeds 10"""
import sys, json, warnings, argparse
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
from itertools import product
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import vep_nachr2.data.loader as L
from vep_nachr2.stats import paired_greater
from vep_nachr2.features.deep_conservation import deep_conservation_features, PAR_COLS
from vep_nachr2.features.thermo_ddg import thermo_features
ap = argparse.ArgumentParser(); ap.add_argument("--n-seeds", type=int, default=10); ap.add_argument("--njobs", type=int, default=3)
ap.add_argument("--modes", nargs="+", default=["paper"])
a = ap.parse_args()
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="final_mapped.xlsx")); df = df.reset_index(drop=True)
X0 = np.load(ROOT / "results" / "paper_cv" / "features.npz")["X_dd"]
y = df.effect.map({"LOF": 0, "No net effect": 1, "GOF": 2}).values
D = deep_conservation_features(df); T = thermo_features(df)
FS = {"base": X0, "base+paralog+ddG": np.hstack([X0, D[:, PAR_COLS], T])}
G = {"paper": L.make_paper_group_key(df)}
grid = [0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
rf = lambda s, bal=True: RandomForestClassifier(300, class_weight="balanced_subsample", n_jobs=a.njobs, random_state=s)
def flat_proba(Xtr, ytr, Xte, s): return rf(s).fit(Xtr, ytr).predict_proba(Xte)
def hier_proba(Xtr, ytr, Xte, s):
    m1 = rf(s).fit(Xtr, (ytr == 1).astype(int)); p1 = m1.predict_proba(Xte)[:, 1]
    e = ytr != 1; m2 = rf(s).fit(Xtr[e], (ytr[e] == 2).astype(int)); p2 = m2.predict_proba(Xte)[:, 1]
    return np.c_[(1 - p1) * (1 - p2), p1, (1 - p1) * p2]
def best_w(P, yy):
    best, bw = -1, np.ones(3)
    for wn, wg in product(grid, grid):
        w = np.array([1.0, wn, wg]); f = f1_score(yy, (P * w).argmax(1), average="macro")
        if f > best: best, bw = f, w
    return bw
res = {}
for mode in a.modes:
    for fs, X in FS.items():
        for mname, fn in [("flat", flat_proba), ("hier", hier_proba)]:
            rows = []
            for s in range(a.n_seeds):
                outer = list(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, G[mode]))
                yt, p0, p1 = [], [], []
                for tr, te in outer:
                    inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=s).split(X[tr], y[tr], G[mode][tr]))
                    P = np.zeros((len(tr), 3))
                    for i1, i2 in inner: P[i2] = fn(X[tr][i1], y[tr][i1], X[tr][i2], s)
                    w = best_w(P, y[tr]); Pt = fn(X[tr], y[tr], X[te], s)
                    yt += list(y[te]); p0 += list(Pt.argmax(1)); p1 += list((Pt * w).argmax(1))
                rows.append(dict(base=f1_score(yt, p0, average="macro"), tuned=f1_score(yt, p1, average="macro"),
                                 micro=f1_score(yt, p0, average="micro"), tuned_micro=f1_score(yt, p1, average="micro")))
            r = pd.DataFrame(rows); k = f"{mode}|{fs}|{mname}"
            res[k] = {c: r[c].tolist() for c in r.columns}
            print(k, "untuned %.4f  tuned %.4f  micro(untuned) %.4f micro(tuned) %.4f" % (r.base.mean(), r.tuned.mean(), r.micro.mean(), r.tuned_micro.mean()), flush=True)
(ROOT / "results" / "hierarchical.json").write_text(json.dumps(res, indent=1))
