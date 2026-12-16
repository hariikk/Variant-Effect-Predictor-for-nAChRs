"""Run L: ThermoMPNN ddG features (+ combinations with paralog conservation). paper & standard CV, RF + CatBoost.
python scripts/run_l_thermo.py --part k/N --n-seeds 5 --n-trials 10 [--outdir thermo_ddg] [--tag _x]"""
import argparse, sys, warnings
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding="utf-8"); warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_xlv_paper_cv as R
from vep_nachr2.config import RESULTS_DIR
from vep_nachr2.features.deep_conservation import deep_conservation_features, PAR_COLS
from vep_nachr2.features.thermo_ddg import thermo_features

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-trials", type=int, default=10); ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--models", nargs="+", default=["random_forest", "catboost"])
    ap.add_argument("--part", default="0/1"); ap.add_argument("--arms", nargs="+", default=None)
    ap.add_argument("--modes", nargs="+", default=["paper", "standard"])
    ap.add_argument("--outdir", default="thermo_ddg"); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out = RESULTS_DIR / a.outdir; out.mkdir(parents=True, exist_ok=True); R.OUT = out
    import vep_nachr2.data.loader as L
    df, _ = L.dedupe_variants(L.load_mutation_data(data_file="final_mapped.xlsx")); df = df.reset_index(drop=True)
    Xd = np.load(RESULTS_DIR / "paper_cv" / "features.npz")["X_dd"]; y = R._labels(df)
    T = thermo_features(df); D = deep_conservation_features(df); Dp = D[:, PAR_COLS]
    arms = {"82-feat baseline": Xd, "+ ddG": np.hstack([Xd, T]), "+ ddG(variant only)": np.hstack([Xd, T[:, :1]]),
            "+ paralog + ddG": np.hstack([Xd, Dp, T])}
    tasks = [(m, n, X) for m in a.modes for n, X in arms.items() if a.arms is None or n in a.arms]
    k, n = (int(v) for v in a.part.split("/"))
    r = R.Runner(a.n_trials, a.n_seeds, a.models, (f"_p{k}of{n}" if n > 1 else "") + a.tag)
    for i, (m, nm, X) in enumerate(tasks):
        if i % n == k: r.run(f"{m} | {nm}", X, y, df, m, "thermo")
main()
