"""
Run: gene-context features v2 — GO + tissue + PPI + disease-association.

Adds a curated disease/phenotype annotation per subunit (GENTLY's recipe) on top
of the 82-feat baseline and the GO/tissue/PPI context features, then runs
gene-aware CV. Answers: does "which disease does a mutation in this gene cause"
add signal over GO/tissue/PPI?

Conditions: baseline 82 | +GO+tissue+PPI | +GO+tissue+PPI+disease
"""
from __future__ import annotations
import argparse, json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vep_nachr2.data.loader import load_mutation_data
from vep_nachr2.training.cross_validation import nested_cross_validation
from vep_nachr2.config import RESULTS_DIR, DEFAULT_SEEDS, LABEL_NAMES

from run_family_and_go import full_features, go_features
from run_tissue_ppi import ppi_features, tissue_features

_EFFECT_MAP = {"LOF": 0, "No net effect": 1, "GOF": 2}

# Curated disease/phenotype association per subunit (from the nAChR literature):
#   CMS = congenital myasthenic syndrome (muscle), ADNFLE = nocturnal frontal lobe
#   epilepsy, NIC = nicotine dependence, SCZ = schizophrenia/psychiatric,
#   HEAR = auditory (cochlear alpha9alpha10).
_DISEASE = {
    "CHRNA1":  (1, 0, 0, 0, 0),   # CMS
    "CHRNA2":  (0, 1, 0, 0, 0),   # ADNFLE
    "CHRNA3":  (0, 0, 1, 0, 0),   # nicotine dependence
    "CHRNA4":  (0, 1, 0, 0, 0),   # ADNFLE
    "CHRNA5":  (0, 0, 1, 0, 0),   # nicotine dependence
    "CHRNA6":  (0, 0, 1, 0, 0),   # nicotine dependence
    "CHRNA7":  (0, 0, 0, 1, 0),   # schizophrenia / neuropsychiatric
    "CHRNA9":  (0, 0, 0, 0, 1),   # auditory
    "CHRNA10": (0, 0, 0, 0, 1),   # auditory
    "CHRNB1":  (1, 0, 0, 0, 0),   # CMS
    "CHRNB2":  (0, 1, 0, 0, 0),   # ADNFLE
    "CHRNB3":  (0, 0, 1, 0, 0),   # nicotine dependence
    "CHRNB4":  (0, 0, 1, 0, 0),   # nicotine dependence
    "CHRND":   (1, 0, 0, 0, 0),   # CMS
    "CHRNE":   (1, 0, 0, 0, 0),   # CMS
    "CHRNG":   (1, 0, 0, 0, 0),   # CMS
}


def disease_features(df):
    X = np.zeros((len(df), 5), dtype=np.float32)
    for i, (_, row) in enumerate(df.iterrows()):
        gene = str(row["subunit"]).upper()
        X[i] = _DISEASE.get(gene, (0, 0, 0, 0, 0))
    return X


_RESULTS: list[dict] = []
_PERSEED: dict[str, list[float]] = {}


def run_cv(X, y, df, model, n_trials, n_seeds):
    cv = nested_cross_validation(
        X=X, y=y, df=df, model_name=model, n_outer_folds=5, n_trials=n_trials,
        seeds=DEFAULT_SEEDS[:n_seeds], cv_mode="standard", verbose=False,
        n_classes=3, label_names=LABEL_NAMES,
    )
    final = cv.get("final", {})
    perseed = [float(r["aggregate"]["macro_f1_mean"]) for r in cv.get("per_seed", [])]
    return final, perseed


def evaluate(X, y, df, label, n_trials, n_seeds, models):
    print(f"\n{'=' * 70}\n{label}  (n={len(y)}, dim={X.shape[1]})", flush=True)
    for m in models:
        res, perseed = run_cv(X, y, df, m, n_trials, n_seeds)
        f1 = res.get("macro_f1_mean", float("nan"))
        print(f"  [{m:20s}] macro-F1 {f1:.4f}", flush=True)
        _RESULTS.append({"condition": label, "model": m, "n": len(y),
                         "dim": int(X.shape[1]), "macro_f1_mean": f1,
                         "macro_f1_std": res.get("macro_f1_std", float("nan"))})
        _PERSEED[f"{label}|{m}"] = perseed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-trials", type=int, default=15)
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--models", nargs="+",
                    default=["random_forest", "catboost", "lightgbm", "xgboost"])
    args = ap.parse_args()

    df = load_mutation_data(data_file="final_mapped.xlsx")
    df = df[df["effect"].isin(_EFFECT_MAP)].reset_index(drop=True)
    y = df["effect"].map(_EFFECT_MAP).values.astype(np.int64)
    print(f"n={len(df)} variants", flush=True)

    X = full_features(df)
    ctx = np.hstack([go_features(df), tissue_features(df), ppi_features(df)])
    dis = disease_features(df)
    print(f"baseline={X.shape} context={ctx.shape} disease={dis.shape}", flush=True)

    evaluate(X, y, df, "82-feat baseline", args.n_trials, args.n_seeds, args.models)
    evaluate(np.hstack([X, ctx]), y, df, "82 + GO/tissue/PPI",
             args.n_trials, args.n_seeds, args.models)
    evaluate(np.hstack([X, ctx, dis]), y, df, "82 + GO/tissue/PPI + disease",
             args.n_trials, args.n_seeds, args.models)

    out_dir = RESULTS_DIR / "gene_context_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(_RESULTS).to_csv(out_dir / "summary.csv", index=False)
    json.dump(_PERSEED, open(out_dir / "perseed.json", "w"), indent=1)
    print(f"\nSaved {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
