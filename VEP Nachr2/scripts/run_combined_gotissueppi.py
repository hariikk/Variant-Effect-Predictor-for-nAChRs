"""
Combined GO + tissue + PPI gene-context features, on the current dataset.

Reuses the feature builders from run_family_and_go (GO) and run_tissue_ppi
(tissue, PPI), then runs gene-aware CV (cv_mode="standard") for:
  baseline 82  |  +GO  |  +tissue  |  +PPI  |  +GO+tissue+PPI

Run from "VEP Nachr2":
    python scripts/run_combined_gotissueppi.py --n-seeds 10
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

# make scripts/ importable so we can reuse the feature builders unchanged
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vep_nachr2.data.loader import load_mutation_data
from vep_nachr2.training.cross_validation import nested_cross_validation
from vep_nachr2.config import RESULTS_DIR, DEFAULT_SEEDS, LABEL_NAMES

from run_family_and_go import full_features, go_features
from run_tissue_ppi import ppi_features, tissue_features

_EFFECT_MAP = {"LOF": 0, "No net effect": 1, "GOF": 2}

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
        _RESULTS.append({
            "condition": label, "model": m, "n": len(y), "dim": int(X.shape[1]),
            "macro_f1_mean": f1,
            "macro_f1_std": res.get("macro_f1_std", float("nan")),
            "mcc_mean": res.get("mcc_mean", float("nan")),
            "balanced_accuracy_mean": res.get("balanced_accuracy_mean", float("nan")),
        })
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
    assert X.shape[0] == len(df), (X.shape, len(df))
    print(f"baseline dim={X.shape}", flush=True)

    feats: dict[str, np.ndarray] = {}
    for name, fn in [("GO", go_features), ("tissue", tissue_features), ("PPI", ppi_features)]:
        try:
            feats[name] = fn(df)
            print(f"  {name}: {feats[name].shape}", flush=True)
        except Exception as e:
            print(f"  ! {name} failed: {type(e).__name__}: {e}", flush=True)

    evaluate(X, y, df, "82-feat baseline", args.n_trials, args.n_seeds, args.models)
    for name in feats:
        evaluate(np.hstack([X, feats[name]]), y, df,
                 f"82 + {name}", args.n_trials, args.n_seeds, args.models)

    if len(feats) == 3:
        Xall = np.hstack([X, feats["GO"], feats["tissue"], feats["PPI"]])
        evaluate(Xall, y, df, "82 + GO + tissue + PPI",
                 args.n_trials, args.n_seeds, args.models)

    out_dir = RESULTS_DIR / "gotissueppi_combined"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(_RESULTS).to_csv(out_dir / "gotissueppi_combined_summary.csv", index=False)
    with open(out_dir / "gotissueppi_combined_perseed.json", "w") as f:
        json.dump(_PERSEED, f, indent=1)
    print(f"\nSaved {out_dir / 'gotissueppi_combined_summary.csv'}")


if __name__ == "__main__":
    main()
