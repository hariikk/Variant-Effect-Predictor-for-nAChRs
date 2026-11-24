"""Export the model's canonical XLSX input to CSV for faster loading.

The loader (`vep_nachr2/data/loader.py`) prefers `final_mapped.csv` when it
exists and falls back to the XLSX otherwise. Re-run this after re-merging or
re-mapping the dataset:

    python scripts/export_final_csv.py
"""

from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def main():
    xlsx = RAW / "final_mapped.xlsx"
    csv = RAW / "final_mapped.csv"
    df = pd.read_excel(xlsx, sheet_name="unique_variants")
    df.to_csv(csv, index=False, encoding="utf-8")
    print(f"Wrote {csv}  ({len(df)} rows × {len(df.columns)} columns)")


if __name__ == "__main__":
    main()
