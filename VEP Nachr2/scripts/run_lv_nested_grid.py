"""Run LV: NESTED small-grid model selection (unbiased version of the Run LIV fixed-config sweep), paper/standard/subunit CV.
Inner loop (grouped like the outer loop) scores every grid config by OOF macro-F1 on the TRAINING rows only; best config
is refit on all training rows and evaluated once on the outer test fold. Optionally also tunes decision multipliers (--weights).
python scripts/run_lv_nested_grid.py --family cb|rf --n-seeds 10 --modes paper standard"""
import sys, json, warnings, argparse
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
from itertools import product
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import vep_nachr2.data.loader as L
from vep_nachr2.stats import paired_greater
ap = argparse.ArgumentParser(); ap.add_argument("--n-seeds", type=int, default=10); ap.add_argument("--njobs", type=int, default=3)
ap.add_argument("--family", default="cb"); ap.add_argument("--modes", nargs="+", default=["paper", "standard"])
ap.add_argument("--feats", default="base"); ap.add_argument("--seed-start", type=int, default=0); ap.add_argument("--weights", action="store_true"); a = ap.parse_args()
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="final_mapped.xlsx")); df = df.reset_index(drop=True)
X = np.load(ROOT / "results" / "paper_cv" / "features.npz")["X_dd"]
if a.feats == "+paralog":
    from vep_nachr2.features.deep_conservation import deep_conservation_features, PAR_COLS
    X = np.hstack([X, deep_conservation_features(df)[:, PAR_COLS]])
elif a.feats == "+gene":  # gene-context blocks: GO + tissue + PPI
    z = np.load(ROOT / "results" / "paper_cv" / "features.npz")
    X = np.hstack([X, z["GO"], z["tissue"], z["PPI"]])
y =df.effect.map({"LOF": 0, "No net effect": 1, "GOF": 2}).values
G = {"paper": L.make_paper_group_key(df), "subunit": L.make_subunit_group_key(df)}
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
if a.family == "cb":
    CF = {f"d{d} it{it}": (lambda s, d=d, it=it: CatBoostClassifier(iterations=it, depth=d, learning_rate=0.05, auto_class_weights="Balanced", verbose=0, random_seed=s, thread_count=a.njobs))
          for d, it in [(3, 150), (3, 300), (4, 150), (6, 300)]}
elif a.family == "et":
    from sklearn.ensemble import ExtraTreesClassifier
    CF = {f"et msl{m} mf{mf}": (lambda s, m=m, mf=mf: ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=m, max_features=mf, n_jobs=a.njobs, random_state=s)) for m in (2, 3, 5, 8) for mf in ("sqrt", 0.3)}
elif a.family == "ens":
    from sklearn.ensemble import ExtraTreesClassifier
    class Ens:
        def __init__(self, s):
            self.ms = [CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, auto_class_weights="Balanced", verbose=0, random_seed=s, thread_count=a.njobs),
                       ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=3, n_jobs=a.njobs, random_state=s),
                       RandomForestClassifier(300, class_weight="balanced_subsample", min_samples_leaf=5, n_jobs=a.njobs, random_state=s)]
        def fit(self, X, y):
            for m in self.ms: m.fit(X, y)
            return self
        def predict_proba(self, X): return np.mean([m.predict_proba(X) for m in self.ms], axis=0)
    CF = {"ens CB+ET+RF": Ens}
else:
    CF = {f"msl{m}": (lambda s, m=m: RandomForestClassifier(300, class_weight="balanced_subsample", min_samples_leaf=m, n_jobs=a.njobs, random_state=s)) for m in (1, 3, 5, 8)}
grid = [0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
def best_w(P, yy):
    best, bw = -1, np.ones(3)
    for wn, wg in product(grid, grid):
        w = np.array([1.0, wn, wg]); f = f1_score(yy, (P * w).argmax(1), average="macro")
        if f > best: best, bw = f, w
    return bw
res = {}
for mode in a.modes:
    rows = []
    for s in range(a.seed_start, a.seed_start + a.n_seeds):
        outer = list(StratifiedKFold(5, shuffle=True, random_state=s).split(X, y)) if mode == "standard" else list(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, G[mode]))
        yt, yp, yw = [], [], []; chosen = []
        for tr, te in outer:
            inner = list(StratifiedKFold(3, shuffle=True, random_state=s).split(X[tr], y[tr])) if mode == "standard" else list(StratifiedGroupKFold(3, shuffle=True, random_state=s).split(X[tr], y[tr], G[mode][tr]))
            oof = {}
            for name, mk in CF.items():
                P = np.zeros((len(tr), 3))
                for i1, i2 in inner: P[i2] = mk(s).fit(X[tr][i1], y[tr][i1]).predict_proba(X[tr][i2])
                oof[name] = P
            sc = {n: f1_score(y[tr], P.argmax(1), average="macro") for n, P in oof.items()}
            bn = max(sc, key=sc.get); chosen.append(bn)
            Pt = CF[bn](s).fit(X[tr], y[tr]).predict_proba(X[te])
            yt += list(y[te]); yp += list(Pt.argmax(1))
            if a.weights: yw += list((Pt * best_w(oof[bn], y[tr])).argmax(1))
        r = dict(seed=s, macro=f1_score(yt, yp, average="macro"), micro=f1_score(yt, yp, average="micro"), chosen=chosen,
                 **{f"f1_{n}": v for n, v in zip(["LOF", "NNE", "GOF"], f1_score(yt, yp, average=None))})
        if a.weights: r["macro_w"] = f1_score(yt, yw, average="macro"); r["micro_w"] = f1_score(yt, yw, average="micro")
        rows.append(r); print(mode, s, round(r["macro"], 4), (round(r["macro_w"], 4) if a.weights else ""), flush=True)
    r = pd.DataFrame(rows); res[mode] = r.to_dict("list")
    print(mode, "MACRO %.4f micro %.4f | LOF %.3f NNE %.3f GOF %.3f" % (r.macro.mean(), r.micro.mean(), r.f1_LOF.mean(), r.f1_NNE.mean(), r.f1_GOF.mean()),
          ("| weighted macro %.4f micro %.4f" % (r.macro_w.mean(), r.micro_w.mean()) if a.weights else ""), flush=True)
(ROOT / "results" / f"nested_grid_{a.family}_{a.feats}{'_w' if a.weights else ''}{'_s'+str(a.seed_start) if a.seed_start else ''}.json").write_text(json.dumps(res))
