"""Metric breakdown for the final model: confusion matrices, per-class TP/FP/FN/precision/recall/F1, and micro / macro / weighted F1.
Re-runs the arms of current_results_table.py (same splits, same seeds) but keeps the predictions.
python -X utf8 scripts/metric_breakdown.py <plus3|plus5> [n_seeds] [n_jobs]"""
import sys, json, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import current_results_table as T          # reads sys.argv[1] (version); loads data once
from current_results_table import *
from sklearn.metrics import confusion_matrix, f1_score
from joblib import Parallel, delayed


def run2(arm, cv, s):
    seq, sp, pv = T.ARMS[arm]; yp = np.zeros(len(T.y), int)
    for tr, ts in T.splits(cv, s):
        A, B = [T.X[tr]], [T.X[ts]]
        if seq: A.append(neighbour_encoding(tr, tr, T.gene, T.pos, T.y, loo=True)); B.append(neighbour_encoding(ts, tr, T.gene, T.pos, T.y, loo=False))
        if sp: A.append(spatial_encoding(tr, tr, T.D3, T.pos, T.y, loo=True)); B.append(spatial_encoding(ts, tr, T.D3, T.pos, T.y, loo=False))
        if pv: A.append(T.PROV[tr]); B.append(T.PROV[ts])
        m = ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=s).fit(np.hstack(A), T.y[tr])
        yp[ts] = m.predict(np.hstack(B))
    cm = confusion_matrix(T.y, yp, labels=[0, 1, 2])
    return arm, cv, s, dict(macro=f1_score(T.y, yp, average="macro"), micro=f1_score(T.y, yp, average="micro"), weighted=f1_score(T.y, yp, average="weighted"),
                            f1=list(f1_score(T.y, yp, average=None)), cm=cm.tolist())


if __name__ == "__main__":
    NS = int(sys.argv[2]) if len(sys.argv) > 2 else 10; NJ = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    res = Parallel(n_jobs=NJ)(delayed(run2)(a, c, s) for c in ("random", "paper", "gene") for a in T.ARMS for s in range(NS))
    out = {}
    for a, c, s, r in res: out.setdefault(f"{a}|{c}", []).append(dict(seed=s, **r))
    json.dump(out, open(RESULTS_DIR / f"metric_breakdown_{T.VER}.json", "w"))
    print("done", len(res))
