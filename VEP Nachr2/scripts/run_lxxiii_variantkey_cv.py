"""Run LXXIII: duplicate-variant honesty check. 41 (gene,pos,wt,mt) keys occur in >1 species (83 rows). Under random CV a twin can sit in train while its partner is tested.
Compare standard StratifiedKFold with StratifiedGroupKFold(groups = variant key), fixed ET / RF / CB, 10 seeds, original 763 and plus 910.   python scripts/run_lxxiii_variantkey_cv.py"""
import sys, json, warnings
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from catboost import CatBoostClassifier
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import vep_nachr2.data.loader as L
from vep_nachr2.config import RESULTS_DIR
from vep_nachr2.stats import paired_greater
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="plus/final_mapped.xlsx")); df = df.reset_index(drop=True)
is_new = (df.entry_by.astype(str) == "CC-verified-2026-12").values; X = np.load(RESULTS_DIR / "plus_X.npz")["X"]; assert len(X) == len(df)
y = df.effect.map({"LOF": 0, "No net effect": 1, "GOF": 2}).values
key = (df.subunit.astype(str) + "|" + df.position.astype(str) + "|" + df.wildtype_aa.astype(str) + "|" + df.variant_aa.astype(str)).values
M = {"ET": lambda s: ExtraTreesClassifier(500, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=1, random_state=s),
     "RF": lambda s: RandomForestClassifier(500, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=1, random_state=s),
     "CB": lambda s: CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, auto_class_weights="Balanced", verbose=0, random_seed=s, thread_count=1)}
def run(mn, idx, s, grouped):
    sp = StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X[idx], y[idx], key[idx]) if grouped else StratifiedKFold(5, shuffle=True, random_state=s).split(X[idx], y[idx])
    yp = np.zeros(len(idx), int)
    for tr, te in sp: yp[te] = np.asarray(M[mn](s).fit(X[idx][tr], y[idx][tr]).predict(X[idx][te])).ravel()
    return [f1_score(y[idx], yp, average="macro"), f1_score(y[idx], yp, average="micro")]
res = {}
for dn, idx in (("original 763", np.where(~is_new)[0]), ("plus 910", np.arange(len(df)))):
    for mn in M:
        r = {}
        for g in (False, True): r[g] = np.array(Parallel(n_jobs=10)(delayed(run)(mn, idx, s, g) for s in range(10)))
        d = r[True][:, 0].mean() - r[False][:, 0].mean(); p = paired_greater(r[False][:, 0], r[True][:, 0])[1]
        res[f"{dn}|{mn}"] = dict(random=r[False].tolist(), keygrouped=r[True].tolist(), delta=d, p_random_greater=p)
        print(f"{dn} {mn}: random {r[False][:,0].mean():.4f}/{r[False][:,1].mean():.4f} | variant-key-grouped {r[True][:,0].mean():.4f}/{r[True][:,1].mean():.4f} | d {d:+.4f} p(random>grouped) {p:.3f}", flush=True)
(RESULTS_DIR / "variantkey_cv.json").write_text(json.dumps(res))
