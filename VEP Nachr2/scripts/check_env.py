"""
Environment sanity check for VEP-nAChR2.

Run after installing dependencies:
    python scripts/check_env.py

Exits non-zero if a required import or data file is missing.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

PKG = Path(__file__).resolve().parents[1]
RAW = PKG / "data" / "raw"

REQUIRED_MODULES = [
    "numpy", "pandas", "scipy", "sklearn", "Bio", "optuna", "joblib",
    "yaml", "tqdm", "openpyxl", "aaindex", "networkx",
    "lightgbm", "xgboost", "catboost", "imblearn",
    "torch", "esm",
]

REQUIRED_FILES = [
    RAW / "final_mapped.csv",
    RAW / "final_mapped.xlsx",
    RAW / "alphamissense" / "nachr_16_genes.tsv",
    RAW / "reference_sequences" / "human" / "CHRNA7.fasta",
    RAW / "reference_sequences" / "mapping" / "mouse_to_human.csv",
    RAW / "reference_sequences" / "mapping" / "rat_to_human.csv",
]

OPTIONAL_FILES = [
    RAW / "structure_files",
    PKG / "results" / "functional_gene" / "go_cache.json",
]


def main() -> int:
    ok = True
    print("Python:", sys.version.split()[0])

    print("\nPackages:")
    for name in REQUIRED_MODULES:
        try:
            mod = importlib.import_module(name)
            ver = getattr(mod, "__version__", "")
            print(f"  OK    {name:<12} {ver}")
        except Exception as e:
            ok = False
            print(f"  MISS  {name:<12} ({type(e).__name__}: {e})")

    print("\nData files:")
    for f in REQUIRED_FILES:
        if f.exists():
            print(f"  OK    {f.relative_to(PKG.parent)}")
        else:
            ok = False
            print(f"  MISS  {f.relative_to(PKG.parent)}")
    for f in OPTIONAL_FILES:
        print(f"  {'OK' if f.exists() else 'opt  '}  {f.relative_to(PKG.parent)}")

    print("\nRuntime:")
    try:
        import torch
        print(f"  CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
    except Exception:
        pass

    try:
        import pandas as pd
        df = pd.read_csv(RAW / "final_mapped.csv")
        print(f"  final_mapped.csv: {df.shape[0]} rows x {df.shape[1]} cols")
    except Exception as e:
        ok = False
        print(f"  could not read final_mapped.csv: {e}")

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED — install missing items above"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
