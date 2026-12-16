"""Assay / disease provenance columns (Run 67).

These five label-free columns describe HOW a variant was studied, not what it does to the protein:
  assay_tevc_only, assay_patch_only, assay_other, assay_both  - from the technique string (two-electrode voltage clamp vs patch / single-channel)
  disease_annotated                                           - 1 if the variant carries a disease annotation (CMS, ADNFLE, nicotine dependence, ...)
On the v3 table they add +0.018 macro-F1 under standard 5-fold CV (ExtraTrees, 10 seeds; +0.017 on fresh seeds; +0.013 on the original 763 rows;
shuffling them within a subunit removes the gain), mostly by telling the model that disease-linked variants are rarely 'no net effect' and that
voltage-clamp mutagenesis scans report many of them.  They mirror reporting habits of the literature (the species flag partly proxies the same thing),
so use them only when the query really has these properties, and report the score with and without them.
"""
from __future__ import annotations
import numpy as np, pandas as pd

COLUMNS = ["assay_tevc_only", "assay_patch_only", "assay_other", "assay_both", "disease_annotated"]


def assay_columns(technique) -> np.ndarray:
    t = pd.Series(technique).astype(str).str.lower()
    tevc = t.str.contains("tevc|two-electrode|oocyte|voltage-clamp").values
    patch = t.str.contains("patch|single-channel|single channel|whole-cell").values
    return np.c_[tevc & ~patch, patch & ~tevc, (~tevc) & (~patch), tevc & patch].astype(float)


def disease_flag(pathology) -> np.ndarray:
    p = pd.Series(pathology)
    return (p.notna() & ~p.astype(str).str.strip().str.lower().isin(["nan", "none", "", "no", "0", "false"])).values.astype(float)[:, None]


def provenance_columns(technique, pathology) -> np.ndarray:
    return np.hstack([assay_columns(technique), disease_flag(pathology)])
