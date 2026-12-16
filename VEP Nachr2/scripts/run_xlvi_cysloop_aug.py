# -*- coding: utf-8 -*-
"""Run XLVI: do training-only Cys-loop homolog rows (GABRB3 -> nAChR positions) help under paper-grouped CV?

Gold rows (763 deduped nAChR variants) are the ONLY rows ever tested. Augmentation rows are appended to every
outer and inner training set (aug_mask in nested_cross_validation). The subunit one-hot of augmentation rows is
zeroed so they cannot shift any nAChR gene's prior. All conditions use the same combined feature matrix.

Conditions: baseline (no aug) | + strict (identical wt or core alignment) | + all mapped rows.
Run from "VEP Nachr2":
    python scripts/run_xlvi_cysloop_aug.py --features-only
    python scripts/run_xlvi_cysloop_aug.py --part 0/3 --n-seeds 5 --n-trials 10
"""
import argparse, json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vep_nachr2.config import DEFAULT_SEEDS, LABEL_NAMES, RESULTS_DIR
from vep_nachr2.data.loader import dedupe_variants, load_mutation_data
from vep_nachr2.stats import per_seed_metric
from vep_nachr2.training.cross_validation import nested_cross_validation
from run_family_and_go import full_features

OUT = RESULTS_DIR / "cysloop_aug"
EMAP = {"LOF": 0, "No net effect": 1, "GOF": 2}
GENE_COLS = list(range(28, 44))   # subunit one-hot inside the 82-feature layout (27=pos_norm, 44-46=species)


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    df_raw = load_mutation_data(data_file="final_mapped.xlsx")
    df, _ = dedupe_variants(df_raw)
    df = df.reset_index(drop=True)
    aug = pd.read_csv(Path(__file__).resolve().parent.parent / "data/raw/cysloop_aug.csv")
    for c in df.columns:
        if c not in aug.columns:
            aug[c] = np.nan
    comb = pd.concat([df, aug[df.columns.tolist() + [c for c in ["map_quality", "homolog"] if c in aug.columns]]],
                     ignore_index=True)
    comb["is_aug"] = [False] * len(df) + [True] * len(aug)
    cache = OUT / "features.npz"
    if cache.exists() and np.load(cache)["X"].shape[0] == len(comb):
        X = np.load(cache)["X"]
    else:
        X = full_features(comb)
        np.savez(cache, X=X)
    return comb, X


class Runner:
    def __init__(self, n_trials, n_seeds, models, suffix):
        self.n_trials, self.n_seeds, self.models = n_trials, n_seeds, models
        self.csv, self.pj = OUT / f"cysloop_summary{suffix}.csv", OUT / f"cysloop_perseed{suffix}.json"
        self.rows = pd.read_csv(self.csv).to_dict("records") if self.csv.exists() else []
        self.ps = json.loads(self.pj.read_text()) if self.pj.exists() else {}

    def run(self, cond, X, y, df, aug_mask):
        print(f"\n[{cond}] n_eval={int((~aug_mask).sum())} n_aug={int(aug_mask.sum())}", flush=True)
        for m in self.models:
            if any(r["condition"] == cond and r["model"] == m and r["n_seeds"] == self.n_seeds for r in self.rows):
                continue
            cv = nested_cross_validation(X=X, y=y, df=df, model_name=m, n_outer_folds=5, n_trials=self.n_trials,
                                         seeds=DEFAULT_SEEDS[: self.n_seeds], cv_mode="paper", verbose=False,
                                         n_classes=3, label_names=LABEL_NAMES,
                                         aug_mask=aug_mask if aug_mask.any() else None)
            f = cv["final"]
            # sanity: test rows must never include aug rows -> total test size per seed == n_eval
            folds = cv["per_seed"][0]["folds"]
            assert sum(x["test_size"] for x in folds) == int((~aug_mask).sum()), "aug row leaked into test"
            row = dict(condition=cond, model=m, n_seeds=self.n_seeds, n_eval=int((~aug_mask).sum()), n_aug=int(aug_mask.sum()))
            for k in ["macro_f1", "micro_f1", "mcc", "balanced_accuracy", "f1_LOF", "f1_No net effect", "f1_GOF"]:
                row[f"{k}_mean"], row[f"{k}_std"] = f.get(f"{k}_mean", np.nan), f.get(f"{k}_std", np.nan)
            self.rows.append(row)
            self.ps[f"{cond}|{m}"] = {"macro_f1": per_seed_metric(cv, "macro_f1"), "micro_f1": per_seed_metric(cv, "micro_f1")}
            print(f"  [{m:14s}] macro {row['macro_f1_mean']:.4f} micro {row['micro_f1_mean']:.4f} "
                  f"(LOF {row['f1_LOF_mean']:.3f} / NNE {row['f1_No net effect_mean']:.3f} / GOF {row['f1_GOF_mean']:.3f})", flush=True)
            pd.DataFrame(self.rows).to_csv(self.csv, index=False)
            self.pj.write_text(json.dumps(self.ps, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-trials", type=int, default=10)
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--models", nargs="+", default=["random_forest", "catboost"])
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--features-only", action="store_true")
    a = ap.parse_args()
    comb, X = build()
    print("combined", X.shape, "aug rows", int(comb.is_aug.sum()), flush=True)
    if a.features_only:
        return
    y = comb["effect"].map(EMAP).values.astype(np.int64)
    is_aug = comb.is_aug.values
    Xz = X.copy()
    Xz[np.ix_(is_aug, GENE_COLS)] = 0.0          # augmentation rows carry no nAChR-gene identity
    strict = is_aug & comb.map_quality.isin(["identical_wt", "core"]).values
    tasks = [
        ("baseline (no aug)", Xz, np.zeros(len(y), bool), is_aug),   # aug rows dropped entirely
        ("+ strict aug (identical wt / core alignment)", Xz, strict, is_aug),
        ("+ all mapped aug", Xz, is_aug.copy(), is_aug),
    ]
    k, n = (int(v) for v in a.part.split("/"))
    r = Runner(a.n_trials, a.n_seeds, a.models, f"_p{k}of{n}" if n > 1 else "")
    for i, (cond, Xc, use, _) in enumerate(tasks):
        if i % n != k:
            continue
        keep = ~is_aug | use                      # rows present in this condition
        sub = np.where(keep)[0]
        mask = is_aug[sub]
        r.run(cond, Xc[sub], y[sub], comb.iloc[sub].reset_index(drop=True), mask)


if __name__ == "__main__":
    main()
