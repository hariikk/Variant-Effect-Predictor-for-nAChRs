"""Run LXIV: reproducible headline table (fixed ExtraTrees, no tuning) with paper-cluster bootstrap CIs and selective-prediction curve.
A: known gene / new study  -> paper-grouped CV, 72 features (drop 3-species conservation + core structure)
B: unseen gene             -> leave-genes-out (gene-grouped) CV, 82 features
C: random CV (literature comparability), 82 features
20 seeds each. CI = bootstrap over paper groups (A, C: papers; B: genes) of the pooled out-of-fold predictions, averaged over seeds.
python scripts/run_lxiv_headline.py"""
import sys, json, warnings
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score, matthews_corrcoef, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import vep_nachr2.data.loader as L
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="final_mapped.xlsx")); df = df.reset_index(drop=True)
X0 = np.load(ROOT / "results" / "paper_cv" / "features.npz")["X_dd"]; y = df.effect.map({"LOF": 0, "No net effect": 1, "GOF": 2}).values
Gp, Gs = L.make_paper_group_key(df), L.make_subunit_group_key(df)
cols72 = np.r_[0:47, 57:82]
mk = lambda s: ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=3, n_jobs=8, random_state=s)
cfgs = {"A paper-grouped (72 feat)": ("paper", cols72, Gp), "B leave-genes-out (82 feat)": ("subunit", np.arange(82), Gs), "C random (82 feat)": ("standard", np.arange(82), None)}
rng = np.random.RandomState(0); N = 20; res = {}; sel_rows = []
def metr(yt, yp): return [f1_score(yt, yp, average="macro"), f1_score(yt, yp, average="micro"), matthews_corrcoef(yt, yp), balanced_accuracy_score(yt, yp), *f1_score(yt, yp, average=None, labels=[0, 1, 2])]
for name, (mode, cols, grp) in cfgs.items():
    preds, probs = [], []
    for s in range(N):
        sp = StratifiedKFold(5, shuffle=True, random_state=s).split(X0, y) if mode == "standard" else StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X0, y, grp)
        P = np.zeros((len(y), 3))
        for tr, te in sp: P[te] = mk(s).fit(X0[tr][:, cols], y[tr]).predict_proba(X0[te][:, cols])
        probs.append(P)
    probs = np.array(probs); preds = probs.argmax(2)
    per_seed = np.array([metr(y, preds[s]) for s in range(N)])
    # bootstrap over groups (rows for random CV)
    g = grp if grp is not None else np.arange(len(y)); ug = np.unique(g); idx_by = {u: np.where(g == u)[0] for u in ug}; boots = []
    for b in range(400):
        pick = np.concatenate([idx_by[u] for u in rng.choice(ug, len(ug))])
        boots.append(np.mean([metr(y[pick], preds[s][pick])[:2] for s in range(0, N, 4)], axis=0))
    boots = np.array(boots)
    res[name] = dict(mean=per_seed.mean(0).tolist(), sd=per_seed.std(0).tolist(), ci_macro=np.percentile(boots[:, 0], [2.5, 97.5]).tolist(), ci_micro=np.percentile(boots[:, 1], [2.5, 97.5]).tolist())
    m = per_seed.mean(0)
    print(f"{name:30s} macro {m[0]:.3f} [{res[name]['ci_macro'][0]:.3f},{res[name]['ci_macro'][1]:.3f}]  micro {m[1]:.3f} [{res[name]['ci_micro'][0]:.3f},{res[name]['ci_micro'][1]:.3f}]  MCC {m[2]:.3f} BA {m[3]:.3f} | LOF {m[4]:.3f} NNE {m[5]:.3f} GOF {m[6]:.3f}", flush=True)
    if mode == "paper":
        Pm = probs.mean(0); conf = Pm.max(1); pr = Pm.argmax(1)
        for q in (0.0, 0.25, 0.5, 0.75):
            t = np.quantile(conf, q); k = conf >= t
            sel_rows.append(dict(coverage=float(k.mean()), min_conf=float(t), accuracy=float((pr[k] == y[k]).mean()), macro_f1=float(f1_score(y[k], pr[k], average="macro"))))
            print(f"   keep top {100*(1-q):3.0f}% most confident: coverage {k.mean():.2f} conf>={t:.2f} acc {sel_rows[-1]['accuracy']:.3f} macro-F1 {sel_rows[-1]['macro_f1']:.3f}", flush=True)
# trivial baselines (identical for all CV)
alw = metr(y, np.zeros(len(y), int)); print("always-LOF baseline: macro %.3f micro %.3f MCC %.3f BA %.3f" % tuple(alw[:4]))
res["baseline_always_LOF"] = alw; res["selective_paper"] = sel_rows
(ROOT / "results" / "headline_et.json").write_text(json.dumps(res, indent=1))
