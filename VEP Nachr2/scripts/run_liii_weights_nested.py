"""Run LIII: decision-weight tuning inside the full nested pipeline (Optuna HPs + inner-OOF class multipliers).
Conditions (each: raw = no weights, W = weights): feature sets base / +paralog; CV modes paper / standard / subunit.
Rows are written for both the tuned ("| W") and the untuned ("| raw") result of the SAME run (identical folds/models).
python scripts/run_liii_weights_nested.py --part k/N --n-seeds 10 --n-trials 10"""
import argparse, sys, warnings, json
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8"); warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_xlv_paper_cv as R
from vep_nachr2.config import RESULTS_DIR, LABEL_NAMES, DEFAULT_SEEDS
from vep_nachr2.features.deep_conservation import deep_conservation_features, PAR_COLS
from vep_nachr2.stats import per_seed_metric
from vep_nachr2.training.cross_validation import nested_cross_validation

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-trials", type=int, default=10); ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--models", nargs="+", default=["random_forest", "catboost"])
    ap.add_argument("--part", default="0/1"); ap.add_argument("--modes", nargs="+", default=["paper", "standard", "subunit"])
    ap.add_argument("--feats", nargs="+", default=["base", "+paralog"]); ap.add_argument("--outdir", default="weights_nested")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out = RESULTS_DIR / a.outdir; out.mkdir(parents=True, exist_ok=True)
    import vep_nachr2.data.loader as L
    df, _ = L.dedupe_variants(L.load_mutation_data(data_file="final_mapped.xlsx")); df = df.reset_index(drop=True)
    Xd = np.load(RESULTS_DIR / "paper_cv" / "features.npz")["X_dd"]; y = R._labels(df)
    D = deep_conservation_features(df)
    FS = {"base": Xd, "+paralog": np.hstack([Xd, D[:, PAR_COLS]])}
    tasks = [(m, f, mo) for mo in a.modes for f in a.feats for m in a.models]
    k, n = (int(v) for v in a.part.split("/"))
    suffix = (f"_p{k}of{n}" if n > 1 else "") + a.tag
    csv, psp = out / f"summary{suffix}.csv", out / f"perseed{suffix}.json"
    rows = pd.read_csv(csv).to_dict("records") if csv.exists() else []
    ps = json.loads(psp.read_text()) if psp.exists() else {}
    for i, (m, f, mo) in enumerate(tasks):
        if i % n != k: continue
        base = f"{mo} | {f}"
        if any(r["condition"] == base + " | W" and r["model"] == m for r in rows): continue
        print(f"\n[{base}] {m}", flush=True)
        cv = nested_cross_validation(X=FS[f], y=y, df=df, model_name=m, n_outer_folds=5, n_trials=a.n_trials,
                                     seeds=DEFAULT_SEEDS[: a.n_seeds], cv_mode=mo, verbose=False, n_classes=3,
                                     label_names=LABEL_NAMES, tune_weights=True)
        for tag, fin, per in [(" | raw", cv["final_raw"], cv["per_seed_raw"]), (" | W", cv["final"], cv["per_seed"])]:
            cvv = {"per_seed": per}
            row = {"condition": base + tag, "model": m, "cv_mode": mo, "n": len(y), "n_seeds": a.n_seeds}
            for kk in ["macro_f1", "micro_f1", "mcc", "balanced_accuracy", "f1_LOF", "f1_No net effect", "f1_GOF"]:
                row[f"{kk}_mean"] = fin.get(f"{kk}_mean", float("nan"))
            rows.append(row)
            ps[f"{base}{tag}|{m}"] = {"macro_f1": per_seed_metric(cvv, "macro_f1"), "micro_f1": per_seed_metric(cvv, "micro_f1")}
            print(f"  {tag.strip(' |'):4s} macro {row['macro_f1_mean']:.4f} micro {row['micro_f1_mean']:.4f} "
                  f"(LOF {row['f1_LOF_mean']:.3f}/NNE {row['f1_No net effect_mean']:.3f}/GOF {row['f1_GOF_mean']:.3f})", flush=True)
        pd.DataFrame(rows).to_csv(csv, index=False); psp.write_text(json.dumps(ps, indent=1))
main()
