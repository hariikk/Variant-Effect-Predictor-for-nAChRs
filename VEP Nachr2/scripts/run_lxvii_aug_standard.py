"""Run LXVII: structure-mapped Cys-loop homolog rows (aug v3; training-only, never tested) under STANDARD (random-fold) CV.
python scripts/run_lxvii_aug_standard.py [--aug data/raw/cysloop_aug_v3.csv] [--tag v3]"""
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
ap = argparse.ArgumentParser(); ap.add_argument("--aug", default="data/raw/cysloop_aug_v3.csv"); ap.add_argument("--tag", default="v3"); ap.add_argument("--n-seeds", type=int, default=10)
ap.add_argument("--extra", default="", help="optional extra nAChR-direct training-only rows CSV (same schema)"); a = ap.parse_args()
GENE_COLS = list(range(28, 44))
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="final_mapped.xlsx")); df = df.reset_index(drop=True)
aug = pd.read_csv(ROOT / a.aug)
for c in df.columns:
    if c not in aug.columns: aug[c] = np.nan
keep = df.columns.tolist() + [c for c in ["map_quality", "homolog"] if c in aug.columns]
comb = pd.concat([df, aug[keep]], ignore_index=True); comb["is_aug"] = [False] * len(df) + [True] * len(aug)
out = ROOT / "results" / f"aug_standard_{a.tag}"; out.mkdir(parents=True, exist_ok=True)
cache = out / "features.npz"
X = np.load(cache)["X"] if cache.exists() and np.load(cache)["X"].shape[0] == len(comb) else full_features(comb)
np.savez(cache, X=X)
gold = ~comb.is_aug.values; ng = int(gold.sum()); ia = np.where(~gold)[0]
X = X.copy(); X[np.ix_(~gold, GENE_COLS)] = 0
y = comb.effect.map({"LOF": 0, "No net effect": 1, "GOF": 2}).values; Xg, yg = X[:ng], y[:ng]
mq = comb.map_quality.fillna("").values
sets = {"baseline": np.array([], int), "+strict (identical_wt/core)": np.where(~gold & np.isin(mq, ["identical_wt", "core"]))[0], "+all mapped": ia,
        "+non-GABRB3 only": np.where(~gold & (comb.homolog.fillna("").values != "GABRB3"))[0], "+GABRB3 only": np.where(~gold & (comb.homolog.fillna("").values == "GABRB3"))[0]}
print({k: len(v) for k, v in sets.items()}, flush=True)
mods = {"ET msl3": lambda s: ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=3, n_jobs=4, random_state=s),
        "RF msl3": lambda s: RandomForestClassifier(500, class_weight="balanced_subsample", min_samples_leaf=3, n_jobs=4, random_state=s),
        "CB d4 it300": lambda s: CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, auto_class_weights="Balanced", verbose=0, random_seed=s, thread_count=4)}
res = {}
for mn, mk in mods.items():
    for sn, ax in sets.items():
        if sn != "baseline" and len(ax) == 0: continue
        r = []
        for s in range(a.n_seeds):
            yt, yp = [], []
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(Xg, yg):
                tri = np.concatenate([tr, ax]); yt += list(yg[te]); yp += list(mk(s).fit(X[tri], y[tri]).predict(Xg[te]))
            r.append((f1_score(yt, yp, average="macro"), f1_score(yt, yp, average="micro"), *f1_score(yt, yp, average=None)))
        res[f"{mn}|{sn}"] = r; r = np.array(r)
        b = np.array(res[f"{mn}|baseline"])[:, 0]; d = r[:, 0].mean() - b.mean(); p = paired_greater(r[:, 0], b)[1] if sn != "baseline" else float("nan")
        print(f"{mn:12s} {sn:30s} n_aug={len(ax):3d} macro {r[:,0].mean():.4f} micro {r[:,1].mean():.4f} LOF {r[:,2].mean():.3f} NNE {r[:,3].mean():.3f} GOF {r[:,4].mean():.3f} d {d:+.4f} p {p:.3f}", flush=True)
        (out / "summary.json").write_text(json.dumps(res))
