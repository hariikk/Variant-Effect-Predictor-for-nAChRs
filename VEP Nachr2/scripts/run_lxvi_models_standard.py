"""Run LXVI: the 10 classical models + ExtraTrees + AdaBoost in the OFFICIAL nested-CV pipeline (Optuna), STANDARD (random-fold) CV only.
python scripts/run_lxvi_models_standard.py --n-seeds 5 --n-trials 10 --tag _s5"""
import argparse, sys, warnings
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding="utf-8"); warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_xlv_paper_cv as R
from vep_nachr2.config import RESULTS_DIR
ap = argparse.ArgumentParser(); ap.add_argument("--n-trials", type=int, default=10); ap.add_argument("--n-seeds", type=int, default=5)
ap.add_argument("--tag", default=""); ap.add_argument("--models", nargs="+", default=["logistic_regression", "svm_rbf", "svm_linear", "random_forest", "lightgbm", "knn", "xgboost", "catboost", "mlp", "gaussian_nb", "extra_trees", "adaboost"])
ap.add_argument("--arm", default="base"); ap.add_argument("--svm-linear-cmax", type=float, default=None, help="cap the SVM-linear C range (libsvm needs hours at C=100 with probability=True)"); a = ap.parse_args()
if a.svm_linear_cmax:
    from vep_nachr2.models.registry import HP_SPACES
    HP_SPACES["svm_linear"]["C"] = ("log_float", 1e-3, a.svm_linear_cmax)
out = RESULTS_DIR / "standard_models"; out.mkdir(parents=True, exist_ok=True); R.OUT = out
import vep_nachr2.data.loader as L
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="final_mapped.xlsx")); df = df.reset_index(drop=True)
Xd = np.load(RESULTS_DIR / "paper_cv" / "features.npz")["X_dd"]; y = R._labels(df)
r = R.Runner(a.n_trials, a.n_seeds, a.models, a.tag)
r.run(f"standard | {a.arm}", Xd, y, df, "standard", "models")
