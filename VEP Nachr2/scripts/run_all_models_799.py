"""Re-run all 10 models on the current 799-row data (baseline 82 vs +context 106),
so slides 7/10/11 use one consistent, latest set of numbers."""
import sys, warnings
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from vep_nachr2.data.loader import load_mutation_data
from vep_nachr2.training.cross_validation import nested_cross_validation
from vep_nachr2.config import RESULTS_DIR, DEFAULT_SEEDS, LABEL_NAMES
from run_family_and_go import full_features, go_features
from run_tissue_ppi import ppi_features, tissue_features

MODELS = ["logistic_regression","svm_rbf","svm_linear","random_forest",
          "lightgbm","knn","mlp","gaussian_nb","xgboost","catboost"]
EFFECT = {"LOF": 0, "No net effect": 1, "GOF": 2}

df = load_mutation_data(data_file="final_mapped.xlsx")
df = df[df["effect"].isin(EFFECT)].reset_index(drop=True)
y = df["effect"].map(EFFECT).values.astype(np.int64)
print(f"n={len(df)}", flush=True)

X = full_features(df)
ctx = np.hstack([go_features(df), tissue_features(df), ppi_features(df)])
print(f"baseline={X.shape} context={ctx.shape}", flush=True)

results = []
for label, Xm in [("baseline_82", X), ("context_106", np.hstack([X, ctx]))]:
    for m in MODELS:
        cv = nested_cross_validation(
            X=Xm, y=y, df=df, model_name=m, n_outer_folds=5, n_trials=15,
            seeds=DEFAULT_SEEDS[:10], cv_mode="standard", verbose=False,
            n_classes=3, label_names=LABEL_NAMES,
        )
        f = cv.get("final", {})
        results.append({"condition": label, "model": m,
                        "macro_f1_mean": f.get("macro_f1_mean", float("nan")),
                        "macro_f1_std": f.get("macro_f1_std", float("nan"))})
        print(f"  {label} {m}: {f.get('macro_f1_mean', float('nan')):.4f}", flush=True)

out = RESULTS_DIR / "all_models_799.csv"
pd.DataFrame(results).to_csv(out, index=False)
print(f"saved {out}", flush=True)
