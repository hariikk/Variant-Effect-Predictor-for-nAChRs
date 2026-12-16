"""Run LXXI: headline table, fixed ExtraTrees (min_samples_leaf 3, 500 trees), standard 5-fold CV, 20 seeds, original 763 rows vs plus (763 + 147 verified rows).
Metrics = mean over seeds; 95% CI = row bootstrap (2000) of the seed-averaged out-of-fold class probabilities.   python scripts/run_lxxi_headline_plus.py"""
import sys, json, warnings
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score, matthews_corrcoef, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import vep_nachr2.data.loader as L
from vep_nachr2.config import RESULTS_DIR
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="plus/final_mapped.xlsx")); df = df.reset_index(drop=True)
is_new = (df.entry_by.astype(str) == "CC-verified-2026-12").values; X = np.load(RESULTS_DIR / "plus_X.npz")["X"]; assert len(X) == len(df)
y = df.effect.map({"LOF": 0, "No net effect": 1, "GOF": 2}).values
def run(idx, s):
    P = np.zeros((len(idx), 3))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X[idx], y[idx]):
        m = ExtraTreesClassifier(500, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=1, random_state=s).fit(X[idx][tr], y[idx][tr]); P[te] = m.predict_proba(X[idx][te])
    return P
def metrics(yt, yp): return [f1_score(yt, yp, average="macro"), f1_score(yt, yp, average="micro"), matthews_corrcoef(yt, yp), balanced_accuracy_score(yt, yp), *f1_score(yt, yp, average=None)]
out = {}; rng = np.random.RandomState(0)
for name, idx in (("original 763 rows", np.where(~is_new)[0]), ("plus: 763 + new rows (all rows)", np.arange(len(df)))):
    Ps = Parallel(n_jobs=8)(delayed(run)(idx, s) for s in range(20)); yt = y[idx]
    per_seed = np.array([metrics(yt, P.argmax(1)) for P in Ps]).mean(0); Pm = np.mean(Ps, 0)
    boot = np.array([metrics(yt[b], Pm.argmax(1)[b]) for b in (rng.randint(0, len(idx), len(idx)) for _ in range(2000))])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0); base = metrics(yt, np.zeros(len(idx), int))
    out[name] = dict(n=int(len(idx)), mean=per_seed.tolist(), lo=lo.tolist(), hi=hi.tolist(), baseline=base)
    if name.startswith("plus"):
        mk = ~is_new[idx]; out[name]["orig_part"] = [float(f1_score(yt[mk], Pm.argmax(1)[mk], average="macro")), float(f1_score(yt[mk], Pm.argmax(1)[mk], average="micro"))]
        out[name]["new_part"] = [float(f1_score(yt[~mk], Pm.argmax(1)[~mk], average="macro")), float(f1_score(yt[~mk], Pm.argmax(1)[~mk], average="micro"))]
    print(name, np.round(per_seed, 4), flush=True)
(RESULTS_DIR / "headline_plus.json").write_text(json.dumps(out))
