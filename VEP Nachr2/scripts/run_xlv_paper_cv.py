"""
Run XLV: leakage-free (paper-grouped) validation + feature-group ablation.

Why: an Opus review of the 799-row data found that predicting each row's PMID-majority
label gets 80.7% accuracy (gene-majority: 55%) and that duplicate variants / papers straddle
train and test under plain StratifiedKFold. So the gene-aware ~0.64 is partly a paper artifact.

Protocol ladder on the 82-feature baseline (RF + CatBoost):
    standard   | raw 799        -- the old headline protocol
    standard   | deduped 763    -- duplicates collapsed / conflicting keys dropped
    paper      | deduped 763    -- NEW HEADLINE: grouped by PMID + variant key (outer AND inner)
    subunit    | deduped 763    -- unseen-gene honesty check
Then, under the paper protocol only:
    arms       : + GO, + tissue, + PPI, + all three gene-context blocks
    ablation   : drop one of the 9 feature groups from the 82-feature baseline

Every run records macro-F1 AND micro-F1 (micro == accuracy for single-label multi-class),
plus MCC, balanced accuracy and per-class F1. Results append to results/paper_cv/*.csv after
each condition, so the run is resumable.

Run from "VEP Nachr2":
    python scripts/run_xlv_paper_cv.py --features-only        # build + cache features first
    python scripts/run_xlv_paper_cv.py --n-seeds 10           # full run (detach it, hours)
    python scripts/run_xlv_paper_cv.py --phases ladder --n-seeds 1 --n-trials 3 --models random_forest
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vep_nachr2.config import DEFAULT_SEEDS, LABEL_NAMES, RESULTS_DIR
from vep_nachr2.data.loader import dedupe_variants, load_mutation_data
from vep_nachr2.stats import paired_greater, per_seed_metric
from vep_nachr2.training.cross_validation import nested_cross_validation

from run_family_and_go import full_features, go_features
from run_tissue_ppi import ppi_features, tissue_features

_EFFECT_MAP = {"LOF": 0, "No net effect": 1, "GOF": 2}
OUT = RESULTS_DIR / "paper_cv"

# Column slices of the 82-feature layout (same as run_xxxiii_group_ablation.py).
FEATURE_GROUPS = {
    "physicochemical": (0, 24), "substitution": (24, 27), "positional": (27, 47),
    "conservation": (47, 50), "structural_core": (50, 57), "esm2": (57, 59),
    "esm_embeddings": (59, 75), "gating": (75, 78), "allosteric_interaction": (78, 82),
}


def _labels(df):
    return df["effect"].map(_EFFECT_MAP).values.astype(np.int64)


def build_features():
    """Return dict with raw/deduped frames + feature blocks; cached to npz."""
    OUT.mkdir(parents=True, exist_ok=True)
    df_raw = load_mutation_data(data_file="final_mapped.xlsx")
    df_dd, conflicts = dedupe_variants(df_raw)
    conflicts.to_csv(OUT / "dedupe_conflicts_for_review.csv", index=False)
    cache = OUT / "features.npz"
    if cache.exists():
        z = np.load(cache)
        if z["X_raw"].shape[0] == len(df_raw) and z["X_dd"].shape[0] == len(df_dd):
            print("features: loaded from cache", flush=True)
            return df_raw, df_dd, {k: z[k] for k in z.files}
    blocks = {"X_raw": full_features(df_raw), "X_dd": full_features(df_dd)}
    for name, fn in [("GO", go_features), ("tissue", tissue_features), ("PPI", ppi_features)]:
        blocks[name] = fn(df_dd)
        print(f"  {name}: {blocks[name].shape}", flush=True)
    np.savez(cache, **blocks)
    return df_raw, df_dd, blocks


class Runner:
    def __init__(self, n_trials, n_seeds, models, suffix=""):
        self.n_trials, self.n_seeds, self.models = n_trials, n_seeds, models
        self.csv = OUT / f"paper_cv_summary{suffix}.csv"
        self.perseed_path = OUT / f"paper_cv_perseed{suffix}.json"
        self.rows = pd.read_csv(self.csv).to_dict("records") if self.csv.exists() else []
        self.perseed = json.loads(self.perseed_path.read_text()) if self.perseed_path.exists() else {}

    def done(self, cond, model):
        return any(r["condition"] == cond and r["model"] == model and r["n_seeds"] == self.n_seeds
                   for r in self.rows)

    def run(self, cond, X, y, df, cv_mode, phase):
        print(f"\n{'=' * 70}\n[{phase}] {cond}  (n={len(y)}, dim={X.shape[1]}, cv={cv_mode})", flush=True)
        for m in self.models:
            if self.done(cond, m):
                print(f"  [{m}] already done, skipping", flush=True)
                continue
            cv = nested_cross_validation(
                X=X, y=y, df=df, model_name=m, n_outer_folds=5, n_trials=self.n_trials,
                seeds=DEFAULT_SEEDS[: self.n_seeds], cv_mode=cv_mode, verbose=False,
                n_classes=3, label_names=LABEL_NAMES,
            )
            f = cv["final"]
            row = {
                "phase": phase, "condition": cond, "model": m, "cv_mode": cv_mode,
                "n": len(y), "dim": int(X.shape[1]), "n_seeds": self.n_seeds,
            }
            for k in ["macro_f1", "micro_f1", "mcc", "balanced_accuracy",
                      "f1_LOF", "f1_No net effect", "f1_GOF"]:
                row[f"{k}_mean"] = f.get(f"{k}_mean", float("nan"))
                row[f"{k}_std"] = f.get(f"{k}_std", float("nan"))
            self.rows.append(row)
            self.perseed[f"{cond}|{m}"] = {
                "macro_f1": per_seed_metric(cv, "macro_f1"),
                "micro_f1": per_seed_metric(cv, "micro_f1"),
            }
            print(f"  [{m:14s}] macro-F1 {row['macro_f1_mean']:.4f}  micro-F1 {row['micro_f1_mean']:.4f}"
                  f"  MCC {row['mcc_mean']:.4f}  (LOF {row['f1_LOF_mean']:.3f} / "
                  f"NNE {row['f1_No net effect_mean']:.3f} / GOF {row['f1_GOF_mean']:.3f})", flush=True)
            pd.DataFrame(self.rows).to_csv(self.csv, index=False)
            self.perseed_path.write_text(json.dumps(self.perseed, indent=1))


def write_stats(models):
    """Paired (by seed) tests: arms vs paper baseline; baseline vs each dropped group."""
    ps = {}
    for f in sorted(OUT.glob("paper_cv_perseed*.json")):
        ps.update(json.loads(f.read_text()))
    base = "paper | 82-feat baseline"
    out = []
    for key, rec in ps.items():
        cond, m = key.rsplit("|", 1)
        cond = cond.strip()
        if m not in models or not (cond.startswith("paper | + ") or cond.startswith("paper | drop_")):
            continue
        b = ps.get(f"{base}|{m}")
        if not b:
            continue
        for met in ("macro_f1", "micro_f1"):
            a, bb = np.array(rec[met]), np.array(b[met])
            if len(a) != len(bb) or len(a) < 3:
                continue
            if cond.startswith("paper | drop_"):   # importance: baseline > dropped
                t, p = paired_greater(bb, a)
                delta = float(a.mean() - bb.mean())  # negative = removing it hurts
            else:                                   # arm: added > baseline
                t, p = paired_greater(a, bb)
                delta = float(a.mean() - bb.mean())
            out.append({"condition": cond, "model": m, "metric": met,
                        "delta_vs_baseline": delta, "t": t, "p_one_sided": p})
    pd.DataFrame(out).to_csv(OUT / "paper_cv_stats.csv", index=False)
    print(f"saved {OUT / 'paper_cv_stats.csv'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-trials", type=int, default=15)
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--models", nargs="+", default=["random_forest", "catboost"])
    ap.add_argument("--phases", nargs="+", default=["ladder", "arms", "ablation"],
                    choices=["ladder", "arms", "ablation"])
    ap.add_argument("--features-only", action="store_true")
    ap.add_argument("--part", default="0/1",
                    help="k/N: run only every N-th task starting at k (parallel processes)")
    ap.add_argument("--stats-only", action="store_true")
    ap.add_argument("--arms-cv", default="paper", choices=["paper", "standard", "subunit"],
                    help="CV mode for the GO/tissue/PPI arms (default paper; 'standard' = random folds)")
    args = ap.parse_args()

    if args.stats_only:
        write_stats(args.models)
        return
    df_raw, df_dd, B = build_features()
    print(f"raw n={len(df_raw)}  deduped n={len(df_dd)}  X_dd={B['X_dd'].shape}", flush=True)
    if args.features_only:
        return
    y_raw, y_dd = _labels(df_raw), _labels(df_dd)
    Xd = B["X_dd"]

    # Ordered task list: (phase, condition, X, y, df, cv_mode). Headline conditions first.
    tasks = []
    if "ladder" in args.phases:
        tasks += [
            ("ladder", "standard | raw 799 | 82-feat baseline", B["X_raw"], y_raw, df_raw, "standard"),
            ("ladder", "standard | 763 deduped | 82-feat baseline", Xd, y_dd, df_dd, "standard"),
            ("ladder", "paper | 82-feat baseline", Xd, y_dd, df_dd, "paper"),
            ("ladder", "gene-grouped | 763 deduped | 82-feat baseline", Xd, y_dd, df_dd, "subunit"),
        ]
    if "arms" in args.phases:
        for name in ["GO", "tissue", "PPI"]:
            tasks.append(("arms", f"{args.arms_cv} | + {name}", np.hstack([Xd, B[name]]), y_dd, df_dd, args.arms_cv))
        tasks.append(("arms", f"{args.arms_cv} | + GO + tissue + PPI",
                      np.hstack([Xd, B["GO"], B["tissue"], B["PPI"]]), y_dd, df_dd, args.arms_cv))
    if "ablation" in args.phases:
        for g, (s_, e_) in FEATURE_GROUPS.items():
            tasks.append(("ablation", f"paper | drop_{g}",
                          np.delete(Xd, list(range(s_, e_)), axis=1), y_dd, df_dd, "paper"))

    k, n_parts = (int(v) for v in args.part.split("/"))
    suffix = f"_p{k}of{n_parts}" if n_parts > 1 else ""
    r = Runner(args.n_trials, args.n_seeds, args.models, suffix)
    for idx, (phase, cond, X, y, df, mode) in enumerate(tasks):
        if idx % n_parts == k:
            r.run(cond, X, y, df, mode, phase)
    if n_parts == 1:
        write_stats(args.models)


if __name__ == "__main__":
    main()
