"""Run XLIX: in-fold neighbourhood label transfer (same-gene neighbours + paralog-aligned partners).
Arms x {paper, standard} CV; RF + CatBoost. Reuses the deep-conservation block for the combined arm.
Run: python scripts/run_xlix_label_transfer.py --part k/N --n-seeds 5 --n-trials 10"""
import argparse, sys, warnings
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding="utf-8"); warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_xlv_paper_cv as R
from vep_nachr2.config import RESULTS_DIR, LABEL_NAMES, DEFAULT_SEEDS
from vep_nachr2.features.deep_conservation import deep_conservation_features
from vep_nachr2.features.label_transfer import LabelTransfer
from vep_nachr2.data.loader import make_paper_group_key
from vep_nachr2.stats import per_seed_metric
from vep_nachr2.training.cross_validation import nested_cross_validation
import json, pandas as pd

OUTD = RESULTS_DIR / "label_transfer"; OUTD.mkdir(parents=True, exist_ok=True)
R.OUT = OUTD

class LTRunner(R.Runner):
    def run_ft(self, cond, X, y, df, cv_mode, phase, ft):
        print(f"\n{'=' * 70}\n[{phase}] {cond}  (n={len(y)}, dim={X.shape[1]}+{ft.n_features if ft else 0}, cv={cv_mode})", flush=True)
        for m in self.models:
            if self.done(cond, m):
                continue
            cv = nested_cross_validation(X=X, y=y, df=df, model_name=m, n_outer_folds=5, n_trials=self.n_trials,
                                         seeds=DEFAULT_SEEDS[: self.n_seeds], cv_mode=cv_mode, verbose=False,
                                         n_classes=3, label_names=LABEL_NAMES, fold_feat=ft)
            f = cv["final"]
            row = {"phase": phase, "condition": cond, "model": m, "cv_mode": cv_mode, "n": len(y),
                   "dim": int(X.shape[1] + (ft.n_features if ft else 0)), "n_seeds": self.n_seeds}
            for k in ["macro_f1", "micro_f1", "mcc", "balanced_accuracy", "f1_LOF", "f1_No net effect", "f1_GOF"]:
                row[f"{k}_mean"] = f.get(f"{k}_mean", float("nan")); row[f"{k}_std"] = f.get(f"{k}_std", float("nan"))
            self.rows.append(row)
            self.perseed[f"{cond}|{m}"] = {"macro_f1": per_seed_metric(cv, "macro_f1"), "micro_f1": per_seed_metric(cv, "micro_f1")}
            print(f"  [{m:14s}] macro-F1 {row['macro_f1_mean']:.4f}  micro-F1 {row['micro_f1_mean']:.4f}  MCC {row['mcc_mean']:.4f}"
                  f"  (LOF {row['f1_LOF_mean']:.3f} / NNE {row['f1_No net effect_mean']:.3f} / GOF {row['f1_GOF_mean']:.3f})", flush=True)
            pd.DataFrame(self.rows).to_csv(self.csv, index=False)
            self.perseed_path.write_text(json.dumps(self.perseed, indent=1))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-trials", type=int, default=10); ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--models", nargs="+", default=["random_forest", "catboost"])
    ap.add_argument("--part", default="0/1"); ap.add_argument("--modes", nargs="+", default=["paper", "standard"])
    ap.add_argument("--radius", type=int, default=3)
    a = ap.parse_args(); R.OUT = OUTD
    import vep_nachr2.data.loader as L
    df, _ = L.dedupe_variants(L.load_mutation_data(data_file="final_mapped.xlsx")); df = df.reset_index(drop=True)
    Xd = np.load(RESULTS_DIR / "paper_cv" / "features.npz")["X_dd"]; y = R._labels(df)
    D = deep_conservation_features(df)
    grp = make_paper_group_key(df)
    tasks = []
    for mode in a.modes:
        g = grp if mode == "paper" else None
        mk = lambda blocks: LabelTransfer(df, y, groups=g, radius=a.radius, blocks=blocks)
        tasks += [
            (mode, "+ LT same-gene", Xd, mk(("same",))),
            (mode, "+ LT paralog", Xd, mk(("paralog",))),
            (mode, "+ LT same + paralog", Xd, mk(("same", "paralog"))),
            (mode, "+ deepcons + LT same + paralog", np.hstack([Xd, D]), mk(("same", "paralog"))),
        ]
    k, n = (int(v) for v in a.part.split("/"))
    r = LTRunner(a.n_trials, a.n_seeds, a.models, f"_p{k}of{n}" if n > 1 else "")
    for i, (mode, name, X, ft) in enumerate(tasks):
        if i % n == k:
            r.run_ft(f"{mode} | {name}", X, y, df, mode, "labeltransfer", ft)
main()
