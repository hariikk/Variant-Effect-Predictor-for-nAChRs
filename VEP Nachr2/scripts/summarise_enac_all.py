"""Summarise the ENaC (VEP-ENAC-upstream) runs: 10 classical models x {plain, position_ssp (repo default), pmid} splitter, combined encoding, 10 Optuna trials, seeds 42-46 (RF also 52-56).
Writes results/enac_all_splitters.txt   python scripts/summarise_enac_all.py"""
import sys, ast
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
E = Path(__file__).resolve().parents[2] / "VEP-ENAC-upstream" / "results"; out = []
models = ["logistic_regression", "svm_rbf", "svm_linear", "random_forest", "lightgbm", "knn", "mlp", "gaussian_nb", "xgboost", "catboost"]
def load(sp, m):
    ds = []
    if m == "random_forest": ds = [E / f"rep_{sp}", E / f"our_check_{sp}"]
    else: ds = [E / f"all_{sp}_{m}"]
    fr = [pd.read_csv(d / "results.csv") for d in ds if (d / "results.csv").exists()]
    return pd.concat(fr) if fr else None
rows = []
for sp in ("plain", "position_ssp", "pmid"):
    for m in models:
        r = load(sp, m)
        if r is None: continue
        r = r.assign(run=r.seed // 1000); g = r.groupby("condition")[["macro_f1", "accuracy"]].mean(); p = r.pivot_table(index=["run", "fold"], columns="condition", values="macro_f1")
        d = p.mixed - p.human_only; w = wilcoxon(d).pvalue if d.abs().sum() > 0 else 1.0
        rows.append(dict(splitter=sp, model=m, n=len(p), human_macro=g.loc["human_only", "macro_f1"], human_micro=g.loc["human_only", "accuracy"], mixed_macro=g.loc["mixed", "macro_f1"], mixed_micro=g.loc["mixed", "accuracy"], delta=d.mean(), p=w))
T = pd.DataFrame(rows); pd.set_option("display.width", 200)
for sp in ("plain", "position_ssp", "pmid"):
    t = T[T.splitter == sp]; out.append(f"\n== splitter: {sp} ==  (human-only vs mixed human+mouse training, tested on the same human folds; macro/micro-F1)\n" + t.drop(columns="splitter").round(3).to_string(index=False))
    out.append(f"mean over models: human_only macro {t.human_macro.mean():.3f} micro {t.human_micro.mean():.3f} | mixed macro {t.mixed_macro.mean():.3f} micro {t.mixed_micro.mean():.3f} | mean delta {t.delta.mean():+.3f}; best human-only model {t.loc[t.human_macro.idxmax(), 'model']} {t.human_macro.max():.3f}; best mixed model {t.loc[t.mixed_macro.idxmax(), 'model']} {t.mixed_macro.max():.3f}")
txt = "\n".join(out); print(txt); (Path(__file__).resolve().parents[1] / "results" / "enac_all_splitters.txt").write_text(txt, encoding="utf-8")
