"""ENaC (VEP-ENAC-upstream) runs with all metrics: macro-F1, micro-F1 (=accuracy), NNE/LOF/GOF F1, p (Wilcoxon, mixed vs human_only on the same human folds).
Per-fold metrics averaged over folds x seeds (test folds are ~11-15 human rows). python scripts/summarise_enac_full_metrics.py [splitter ...]"""
import sys, ast
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
E = Path(__file__).resolve().parents[2] / "VEP-ENAC-upstream" / "results"
models = ["logistic_regression", "svm_rbf", "svm_linear", "random_forest", "lightgbm", "knn", "mlp", "gaussian_nb", "xgboost", "catboost"]
def load(sp, m):
    ds = [E / f"rep_{sp}", E / f"our_check_{sp}"] if m == "random_forest" else [E / f"all_{sp}_{m}"]
    fr = [pd.read_csv(d / "results.csv") for d in ds if (d / "results.csv").exists()]
    return pd.concat(fr) if fr else None
def table(sp):
    L = ["| model | training | macro-F1 | micro-F1 | NNE-F1 | LOF-F1 | GOF-F1 | p-value |", "|---|---|---|---|---|---|---|---|"]; agg = []
    for m in models:
        r = load(sp, m)
        if r is None: continue
        r = r.assign(run=r.seed // 1000); pc = np.array([ast.literal_eval(x) for x in r.per_class_f1]); r[["lof", "nne", "gof"]] = pc
        p = r.pivot_table(index=["run", "fold"], columns="condition", values="macro_f1"); d = p.mixed - p.human_only
        pv = wilcoxon(d).pvalue if d.abs().sum() > 0 else 1.0
        for cond in ("human_only", "mixed"):
            g = r[r.condition == cond]; row = [g.macro_f1.mean(), g.accuracy.mean(), g.nne.mean(), g.lof.mean(), g.gof.mean()]
            agg.append((cond, *row)); L.append(f"| {m} | {cond} | " + " | ".join(f"{x:.3f}" for x in row) + f" | {'' if cond=='human_only' else f'{pv:.3f}'} |")
    a = pd.DataFrame(agg, columns=["cond", "macro", "micro", "nne", "lof", "gof"]).groupby("cond").mean()
    for cond in ("human_only", "mixed"):
        L.append(f"| **mean of models** | {cond} | " + " | ".join(f"{a.loc[cond, c]:.3f}" for c in ["macro", "micro", "nne", "lof", "gof"]) + " | |")
    return "\n".join(L)
for sp in (sys.argv[1:] or ["pmid", "plain"]): print(f"\n### ENaC, splitter = {sp}\n" + table(sp))
