"""Run XLVIII: deep ortholog + paralog conservation features (Ensembl Compara) vs the weak 3-species conservation.

Arms (each run under paper CV AND random CV; RF + CatBoost; same seeds in every arm so paired tests work):
  baseline            82 features
  + deep orth (10)    orth_* columns
  + paralog (7)       par_* columns
  + both (17)
  replace             old conservation cols 47:50 swapped for the 17 deep columns
Run from "VEP Nachr2":  python scripts/run_xlviii_deep_conservation.py --part k/10 --n-seeds 5 --n-trials 10
"""
import argparse, sys, warnings
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding="utf-8"); warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_xlv_paper_cv as R
from vep_nachr2.config import RESULTS_DIR
from vep_nachr2.features.deep_conservation import deep_conservation_features, ORTH_COLS, PAR_COLS

OUTD = RESULTS_DIR / "deep_conservation"; OUTD.mkdir(parents=True, exist_ok=True)
R.OUT = OUTD

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-trials", type=int, default=10); ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--models", nargs="+", default=["random_forest", "catboost"])
    ap.add_argument("--part", default="0/1"); ap.add_argument("--arms", nargs="+", default=None); ap.add_argument("--outdir", default="deep_conservation"); ap.add_argument("--tag", default=""); ap.add_argument("--modes", nargs="+", default=["paper", "standard"])
    a = ap.parse_args()
    global OUTD
    OUTD = RESULTS_DIR / a.outdir; OUTD.mkdir(parents=True, exist_ok=True); R.OUT = OUTD
    # features: reuse cached 82-feat matrix from the paper-CV run
    import vep_nachr2.data.loader as L
    df_raw = L.load_mutation_data(data_file="final_mapped.xlsx"); df, _ = L.dedupe_variants(df_raw)
    df = df.reset_index(drop=True)
    z = np.load(RESULTS_DIR / "paper_cv" / "features.npz"); Xd = z["X_dd"]; assert len(Xd) == len(df)
    y = R._labels(df)
    D = deep_conservation_features(df)
    Do, Dp = D[:, ORTH_COLS], D[:, PAR_COLS]
    arms = {
        "82-feat baseline": Xd,
        "+ deep orth": np.hstack([Xd, Do]),
        "+ paralog": np.hstack([Xd, Dp]),
        "+ deep orth + paralog": np.hstack([Xd, D]),
        "replace old conservation": np.hstack([np.delete(Xd, range(47, 50), axis=1), D]),
    }
    tasks = [(m, n, X) for m in a.modes for n, X in arms.items() if a.arms is None or n in a.arms]
    k, n = (int(v) for v in a.part.split("/"))
    r = R.Runner(a.n_trials, a.n_seeds, a.models, (f"_p{k}of{n}" if n > 1 else "") + a.tag)
    for i, (m, n_, X) in enumerate(tasks):
        if i % n == k:
            r.run(f"{m} | {n_}", X, y, df, m, "deepcons")
main()
