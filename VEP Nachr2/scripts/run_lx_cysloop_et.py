"""Run LX: GABRB3 cys-loop training-only augmentation re-tested with fixed ExtraTrees / CatBoost under paper CV (10 seeds)."""
import sys, json, warnings
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from catboost import CatBoostClassifier
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import vep_nachr2.data.loader as L
from vep_nachr2.stats import paired_greater
import run_xlvi_cysloop_aug as C
comb, X = C.build()
gold = ~comb.is_aug.values; ng = int(gold.sum())
X = X.copy(); X[~gold][:, C.GENE_COLS] = 0; X[np.ix_(~gold, C.GENE_COLS)] = 0
y = comb.effect.map({"LOF": 0, "No net effect": 1, "GOF": 2}).values
Gg = L.make_paper_group_key(comb[gold].reset_index(drop=True))
strict = (comb.map_quality.isin(["identical_wt", "core"]).values & ~gold) if "map_quality" in comb else ~gold
sets = {"baseline": np.array([], int), "+18 strict": np.where(strict)[0], "+49 all": np.where(~gold)[0]}
mods = {"ET msl3": lambda s: ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=3, n_jobs=3, random_state=s),
        "CB d4 it300": lambda s: CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, auto_class_weights="Balanced", verbose=0, random_seed=s, thread_count=3)}
Xg, yg = X[:ng], y[:ng]; res = {}
for mn, mk in mods.items():
    for sn, ax in sets.items():
        r = []
        for s in range(10):
            yt, yp = [], []
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(Xg, yg, Gg):
                tri = np.concatenate([tr, ax]); yt += list(yg[te]); yp += list(mk(s).fit(X[tri], y[tri]).predict(Xg[te]))
            r.append((f1_score(yt, yp, average="macro"), f1_score(yt, yp, average="micro"), *f1_score(yt, yp, average=None)))
        res[f"{mn}|{sn}"] = r; r = np.array(r)
        b = np.array(res[f"{mn}|baseline"])[:, 0]; d = r[:, 0].mean() - b.mean(); p = paired_greater(r[:, 0], b)[1] if sn != "baseline" else float("nan")
        print(f"{mn:12s} {sn:12s} macro {r[:,0].mean():.4f} micro {r[:,1].mean():.4f} NNE {r[:,3].mean():.3f} d {d:+.4f} p {p:.3f}", flush=True)
(ROOT / "results" / "cysloop_et.json").write_text(json.dumps(res))
