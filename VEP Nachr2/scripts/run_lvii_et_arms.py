"""Run LVII: feature arms + group ablations with the strongest simple model (ExtraTrees, min_samples_leaf=3, 500 trees,
balanced_subsample) under paper / standard / subunit CV, 10 seeds, paired-by-seed tests vs the 82-feature ET baseline.
Exploratory (many arms): treat single p-values with care.
python scripts/run_lvii_et_arms.py --n-seeds 10"""
import sys, json, warnings, argparse
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import vep_nachr2.data.loader as L
from vep_nachr2.stats import paired_greater
from vep_nachr2.features.deep_conservation import deep_conservation_features, PAR_COLS, ORTH_COLS
from vep_nachr2.features.thermo_ddg import thermo_features
ap = argparse.ArgumentParser(); ap.add_argument("--n-seeds", type=int, default=10); ap.add_argument("--njobs", type=int, default=3)
ap.add_argument("--modes", nargs="+", default=["paper", "standard", "subunit"]); ap.add_argument("--part", default="0/1"); a = ap.parse_args()
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="final_mapped.xlsx")); df = df.reset_index(drop=True)
z = np.load(ROOT / "results" / "paper_cv" / "features.npz"); X0 = z["X_dd"]
y = df.effect.map({"LOF": 0, "No net effect": 1, "GOF": 2}).values
G = {"paper": L.make_paper_group_key(df), "subunit": L.make_subunit_group_key(df)}
D = deep_conservation_features(df); T = thermo_features(df)
GR = {"physicochemical": (0, 24), "substitution": (24, 27), "positional": (27, 47), "conservation": (47, 50), "structural_core": (50, 57),
      "esm2": (57, 59), "esm_embeddings": (59, 75), "gating": (75, 78), "allosteric_interaction": (78, 82)}
arms = {"82-feat baseline": X0, "+ GO": np.hstack([X0, z["GO"]]), "+ tissue": np.hstack([X0, z["tissue"]]), "+ PPI": np.hstack([X0, z["PPI"]]),
        "+ GO+tissue+PPI": np.hstack([X0, z["GO"], z["tissue"], z["PPI"]]), "+ paralog": np.hstack([X0, D[:, PAR_COLS]]),
        "+ deep orth": np.hstack([X0, D[:, ORTH_COLS]]), "+ paralog+orth": np.hstack([X0, D]), "+ ddG": np.hstack([X0, T]),
        "replace conservation (deep17)": np.hstack([np.delete(X0, range(47, 50), 1), D])}
for g, (s0, e0) in GR.items(): arms[f"drop_{g}"] = np.delete(X0, range(s0, e0), 1)
mk = lambda s: ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=3, n_jobs=a.njobs, random_state=s)
k0, n0 = (int(v) for v in a.part.split("/"))
out = {}
for mode in a.modes:
    for i, (name, X) in enumerate(arms.items()):
        if i % n0 != k0: continue
        r = []
        for s in range(a.n_seeds):
            sp = StratifiedKFold(5, shuffle=True, random_state=s).split(X, y) if mode == "standard" else StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, G[mode])
            yt, yp = [], []
            for tr, te in sp: yt += list(y[te]); yp += list(mk(s).fit(X[tr], y[tr]).predict(X[te]))
            r.append((f1_score(yt, yp, average="macro"), f1_score(yt, yp, average="micro"), *f1_score(yt, yp, average=None)))
        out[f"{mode}|{name}"] = r; r = np.array(r)
        print(f"{mode:8s} {name:30s} macro {r[:,0].mean():.4f} micro {r[:,1].mean():.4f} | LOF {r[:,2].mean():.3f} NNE {r[:,3].mean():.3f} GOF {r[:,4].mean():.3f}", flush=True)
(ROOT / "results" / f"et_arms_p{k0}of{n0}.json").write_text(json.dumps(out))
