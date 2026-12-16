"""Run LXIX: does adding the hand-verified NEW nAChR rows (data/raw/plus/final_mapped.xlsx) help? STANDARD (random-fold) CV only.
 A  eval on the ORIGINAL rows, train on original folds                        (baseline)
 B  eval on the ORIGINAL rows, train on original folds + ALL new rows          (does more data help the old rows?)
 C  pooled CV over original+new rows; report overall / original-only / new-only (new dataset's own performance)
python scripts/run_lxix_plus.py [--n-seeds 10] [--tag x]"""
import sys, json, argparse, warnings
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from catboost import CatBoostClassifier
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import vep_nachr2.data.loader as L
from vep_nachr2.stats import paired_greater
from run_family_and_go import full_features
ap = argparse.ArgumentParser(); ap.add_argument("--n-seeds", type=int, default=10); ap.add_argument("--tag", default="x"); ap.add_argument("--data", default="plus"); ap.add_argument("--models", nargs="+", default=["ET", "RF", "CB"]); a = ap.parse_args()
df, conf = L.dedupe_variants(L.load_mutation_data(data_file=f"{a.data}/final_mapped.xlsx")); df = df.reset_index(drop=True)
is_new = (df.entry_by.astype(str) == "CC-verified-2026-12").values
print("rows", len(df), "new", int(is_new.sum()), "| new label counts", df[is_new].effect.value_counts().to_dict(), flush=True)
out = ROOT / "results" / f"plus_{a.tag}"; out.mkdir(parents=True, exist_ok=True)
X = full_features(df); y = df.effect.map({"LOF": 0, "No net effect": 1, "GOF": 2}).values
io, inw = np.where(~is_new)[0], np.where(is_new)[0]
M = {"ET": lambda s: ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=3, n_jobs=4, random_state=s),
     "RF": lambda s: RandomForestClassifier(500, class_weight="balanced_subsample", min_samples_leaf=3, n_jobs=4, random_state=s),
     "CB": lambda s: CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, auto_class_weights="Balanced", verbose=0, random_seed=s, thread_count=4)}
def sc(yt, yp): return [f1_score(yt, yp, average="macro"), f1_score(yt, yp, average="micro"), *f1_score(yt, yp, average=None)]
res = {}
for mn in a.models:
    A, B, C, Co, Cn = [], [], [], [], []
    for s in range(a.n_seeds):
        ya, pa, pb = [], [], []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X[io], y[io]):
            tr, te = io[tr], io[te]
            ya += list(y[te]); pa += list(M[mn](s).fit(X[tr], y[tr]).predict(X[te])); pb += list(M[mn](s).fit(X[np.concatenate([tr, inw])], y[np.concatenate([tr, inw])]).predict(X[te]))
        A.append(sc(ya, pa)); B.append(sc(ya, pb))
        yt, yp, idx = [], [], []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
            yt += list(y[te]); yp += list(M[mn](s).fit(X[tr], y[tr]).predict(X[te])); idx += list(te)
        yt, yp, idx = np.array(yt), np.array(yp), np.array(idx); C.append(sc(yt, yp)); mk = ~is_new[idx]
        Co.append(sc(yt[mk], yp[mk])); Cn.append(sc(yt[~mk], yp[~mk]))
    res[mn] = dict(A=A, B=B, C=C, Co=Co, Cn=Cn)
    A_, B_ = np.array(A), np.array(B); d = B_[:, 0].mean() - A_[:, 0].mean(); p = paired_greater(B_[:, 0], A_[:, 0])[1]
    print(f"{mn}: A orig-only {A_[:,0].mean():.4f}/{A_[:,1].mean():.4f} | B +new in train {B_[:,0].mean():.4f}/{B_[:,1].mean():.4f} (d {d:+.4f}, p {p:.3f}) | "
          f"C pooled {np.mean(C,0)[0]:.4f}/{np.mean(C,0)[1]:.4f}  orig-part {np.mean(Co,0)[0]:.4f}  new-part {np.mean(Cn,0)[0]:.4f}/{np.mean(Cn,0)[1]:.4f}", flush=True)
    (out / "summary.json").write_text(json.dumps(res))
