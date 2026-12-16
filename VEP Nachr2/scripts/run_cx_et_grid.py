"""Run CX: ExtraTrees settings on top of both neighbour blocks (14-config grid chosen on seeds 0-9, confirmed on seeds 10-19).   python scripts/run_cx_et_grid.py n_jobs"""
import sys, json
from joblib import Parallel, delayed
from exp_common_plus import *
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
from vep_nachr2.features.spatial_encoding import spatial_encoding
df, X, y, is_new = load_plus("plus3"); gene = df.subunit.values; pos = df.position.values.astype(float); D3 = np.load(RESULTS_DIR / "d3_plus3.npy")
CFG = {"ref (sqrt, leaf3)": dict(max_features="sqrt", min_samples_leaf=3), "leaf1": dict(max_features="sqrt", min_samples_leaf=1), "leaf2": dict(max_features="sqrt", min_samples_leaf=2), "leaf5": dict(max_features="sqrt", min_samples_leaf=5),
       "mf0.2": dict(max_features=0.2, min_samples_leaf=3), "mf0.35": dict(max_features=0.35, min_samples_leaf=3), "mf0.5": dict(max_features=0.5, min_samples_leaf=3), "mf0.2 leaf2": dict(max_features=0.2, min_samples_leaf=2),
       "log2": dict(max_features="log2", min_samples_leaf=3), "n1500": dict(max_features="sqrt", min_samples_leaf=3, n_estimators=1500), "depth12": dict(max_features="sqrt", min_samples_leaf=3, max_depth=12),
       "ccp": dict(max_features="sqrt", min_samples_leaf=3, ccp_alpha=0.002), "mf0.1": dict(max_features=0.1, min_samples_leaf=3), "mf0.15 leaf4": dict(max_features=0.15, min_samples_leaf=4)}
def run(cfg, s):
    kw = dict(n_estimators=500, class_weight="balanced_subsample", n_jobs=1, random_state=s); kw.update(cfg); yp = np.zeros(len(y), int)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        Xtr = np.hstack([X[tr], neighbour_encoding(tr, tr, gene, pos, y, loo=True), spatial_encoding(tr, tr, D3, pos, y, loo=True)])
        Xte = np.hstack([X[te], neighbour_encoding(te, tr, gene, pos, y, loo=False), spatial_encoding(te, tr, D3, pos, y, loo=False)])
        yp[te] = ExtraTreesClassifier(**kw).fit(Xtr, y[tr]).predict(Xte)
    return sc(y, yp)
nj = int(sys.argv[1]); res = {}
for nm, cfg in CFG.items():
    res[f"{nm}|0-9"] = Parallel(n_jobs=nj)(delayed(run)(cfg, s) for s in range(10))
    print(nm, "seeds 0-9: " + compare(nm, res["ref (sqrt, leaf3)|0-9"], res[f"{nm}|0-9"]), flush=True)
best = sorted([k for k in CFG if k != "ref (sqrt, leaf3)"], key=lambda k: -np.mean(res[f"{k}|0-9"], 0)[0])[:3]; print("top 3 on seeds 0-9:", best)
for nm in ["ref (sqrt, leaf3)"] + best:
    res[f"{nm}|10-19"] = Parallel(n_jobs=nj)(delayed(run)(CFG[nm], s) for s in range(10, 20))
    print(nm, "seeds 10-19: " + compare(nm, res["ref (sqrt, leaf3)|10-19"], res[f"{nm}|10-19"]), flush=True)
(RESULTS_DIR / "et_grid_both_blocks.json").write_text(json.dumps(res))
