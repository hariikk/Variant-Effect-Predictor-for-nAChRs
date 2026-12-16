"""Audit: is results/plus3_X.npz identical to a fresh feature build from the v3 table (guards against a stale cache of equal length)?  python scripts/audit_cache_vs_fresh.py"""
import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import vep_nachr2.data.loader as L
from run_family_and_go import full_features
for v in ("plus3",):
    df, _ = L.dedupe_variants(L.load_mutation_data(data_file=f"{v}/final_mapped.xlsx")); df = df.reset_index(drop=True)
    Xc = np.load(ROOT / "results" / f"{v}_X.npz")["X"]; Xf = full_features(df)
    print(v, "cache", Xc.shape, "fresh", Xf.shape, "identical:", np.allclose(Xc, Xf, equal_nan=True), "max abs diff", float(np.nanmax(np.abs(Xc - Xf))))
    print("NaN in X:", int(np.isnan(Xf).sum()), "inf:", int(np.isinf(Xf).sum()), "constant cols:", int((Xf.std(0) == 0).sum()))
