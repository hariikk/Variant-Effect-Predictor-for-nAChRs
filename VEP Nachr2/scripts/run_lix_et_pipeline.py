"""Run LIX: ExtraTrees inside the OFFICIAL nested-CV pipeline (Optuna over a narrow space), paper/standard/subunit, 10 seeds.
python scripts/run_lix_et_pipeline.py --modes paper --arms base ddG --tag _x"""
import argparse, sys, warnings
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding="utf-8"); warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_xlv_paper_cv as R
from vep_nachr2.config import RESULTS_DIR
from vep_nachr2.features.thermo_ddg import thermo_features
ap = argparse.ArgumentParser(); ap.add_argument("--n-trials", type=int, default=10); ap.add_argument("--n-seeds", type=int, default=10)
ap.add_argument("--modes", nargs="+", default=["paper"]); ap.add_argument("--arms", nargs="+", default=["base"]); ap.add_argument("--tag", default="")
ap.add_argument("--models", nargs="+", default=["extra_trees"]); a = ap.parse_args()
out = RESULTS_DIR / "et_pipeline"; out.mkdir(parents=True, exist_ok=True); R.OUT = out
import vep_nachr2.data.loader as L
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="final_mapped.xlsx")); df = df.reset_index(drop=True)
Xd = np.load(RESULTS_DIR / "paper_cv" / "features.npz")["X_dd"]; y = R._labels(df)
FS = {"base": Xd, "ddG": np.hstack([Xd, thermo_features(df)])}
r = R.Runner(a.n_trials, a.n_seeds, a.models, a.tag)
for mode in a.modes:
    for arm in a.arms: r.run(f"{mode} | {arm}", FS[arm], y, df, mode, "etpipe")
