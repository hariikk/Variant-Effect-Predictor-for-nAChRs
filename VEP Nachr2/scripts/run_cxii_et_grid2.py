"""Run CX: ExtraTrees settings on top of both neighbour blocks (second grid around min_samples_leaf=2, chosen on seeds 0-9, confirmed on seeds 10-19).   python scripts/run_cx_et_grid.py n_jobs"""
import sys, json
from joblib import Parallel, delayed
from exp_common_plus import *
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
from vep_nachr2.features.spatial_encoding import spatial_encoding
df, X, y, is_new = load_plus("plus3"); gene = df.subunit.values; pos = df.position.values.astype(float); D3 = np.load(RESULTS_DIR / "d3_plus3.npy")
CFG = {"ref (leaf2)": dict(max_features="sqrt", min_samples_leaf=2), "entropy": dict(criterion="entropy", min_samples_leaf=2), "log_loss": dict(criterion="log_loss", min_samples_leaf=2),
       "no class weight": dict(class_weight=None, min_samples_leaf=2), "balanced (not subsample)": dict(class_weight="balanced", min_samples_leaf=2),
       "mf0.15": dict(max_features=0.15, min_samples_leaf=2), "mf0.25": dict(max_features=0.25, min_samples_leaf=2), "split5": dict(min_samples_split=5, min_samples_leaf=2), "split4 leaf1": dict(min_samples_split=4, min_samples_leaf=1),
       "n1000": dict(n_estimators=1000, min_samples_leaf=2), "leaf2 depth20": dict(max_depth=20, min_samples_leaf=2)}
def run(cfg, s):
    kw = dict(n_estimators=500, class_weight="balanced_subsample", n_jobs=1, random_state=s); kw.update(cfg); kw.setdefault("min_samples_leaf", 2); yp = np.zeros(len(y), int)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        Xtr = np.hstack([X[tr], neighbour_encoding(tr, tr, gene, pos, y, loo=True), spatial_encoding(tr, tr, D3, pos, y, loo=True)])
        Xte = np.hstack([X[te], neighbour_encoding(te, tr, gene, pos, y, loo=False), spatial_encoding(te, tr, D3, pos, y, loo=False)])
        yp[te] = ExtraTreesClassifier(**kw).fit(Xtr, y[tr]).predict(Xte)
    return sc(y, yp)
nj = int(sys.argv[1]); res = {}
for nm, cfg in CFG.items():
    res[f"{nm}|0-9"] = Parallel(n_jobs=nj)(delayed(run)(cfg, s) for s in range(10))
    print(nm, "seeds 0-9: " + compare(nm, res["ref (leaf2)|0-9"], res[f"{nm}|0-9"]), flush=True)
best = sorted([k for k in CFG if k != "ref (leaf2)"], key=lambda k: -np.mean(res[f"{k}|0-9"], 0)[0])[:3]; print("top 3 on seeds 0-9:", best)
for nm in ["ref (leaf2)"] + best:
    res[f"{nm}|10-19"] = Parallel(n_jobs=nj)(delayed(run)(CFG[nm], s) for s in range(10, 20))
    print(nm, "seeds 10-19: " + compare(nm, res["ref (leaf2)|10-19"], res[f"{nm}|10-19"]), flush=True)
(RESULTS_DIR / "et_grid2_leaf2.json").write_text(json.dumps(res))
