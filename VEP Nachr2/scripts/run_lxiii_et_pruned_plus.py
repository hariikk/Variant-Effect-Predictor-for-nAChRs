"""Run LXIII: extra feature blocks on top of the pruned (drop conservation + structural_core) ExtraTrees feature set, paper CV, seeds 0-19."""
import sys, json, warnings
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import vep_nachr2.data.loader as L
from vep_nachr2.stats import paired_greater
from vep_nachr2.features.deep_conservation import deep_conservation_features, PAR_COLS, ORTH_COLS
from vep_nachr2.features.thermo_ddg import thermo_features
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="final_mapped.xlsx")); df = df.reset_index(drop=True)
z = np.load(ROOT / "results" / "paper_cv" / "features.npz"); X0 = z["X_dd"]; y = df.effect.map({"LOF": 0, "No net effect": 1, "GOF": 2}).values
G = L.make_paper_group_key(df)
cols = np.r_[0:47, 57:82]; P = X0[:, cols]
D = deep_conservation_features(df); T = thermo_features(df)
arms = {"pruned 72": P, "+ ddG": np.hstack([P, T]), "+ paralog": np.hstack([P, D[:, PAR_COLS]]), "+ deep orth": np.hstack([P, D[:, ORTH_COLS]]),
        "+ deep17": np.hstack([P, D]), "+ GO+tissue+PPI": np.hstack([P, z["GO"], z["tissue"], z["PPI"]]), "+ PPI": np.hstack([P, z["PPI"]]),
        "+ ddG + paralog": np.hstack([P, T, D[:, PAR_COLS]])}
mk = lambda s: ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=3, n_jobs=6, random_state=s)
out = {}
for seeds, tag in ((range(0, 10), "s0-9"), (range(10, 20), "s10-19")):
    base = None
    for nm, X in arms.items():
        r = []
        for s in seeds:
            yt, yp = [], []
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, G): yt += list(y[te]); yp += list(mk(s).fit(X[tr], y[tr]).predict(X[te]))
            r.append((f1_score(yt, yp, average="macro"), f1_score(yt, yp, average="micro"), *f1_score(yt, yp, average=None)))
        r = np.array(r); out[f"{tag}|{nm}"] = r.tolist(); base = r if base is None else base
        p = paired_greater(r[:, 0], base[:, 0])[1] if nm != "pruned 72" else float("nan")
        print(f"{tag:7s} {nm:18s} macro {r[:,0].mean():.4f} micro {r[:,1].mean():.4f} NNE {r[:,3].mean():.3f} d {r[:,0].mean()-base[:,0].mean():+.4f} p {p:.3f}", flush=True)
(ROOT / "results" / "et_pruned_plus.json").write_text(json.dumps(out))
