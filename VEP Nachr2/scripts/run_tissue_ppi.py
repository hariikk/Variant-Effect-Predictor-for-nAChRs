"""
Run 45: tissue-expression + protein-protein-interaction (PPI) gene features.

The GO/tissue gain in Run 42 (+0.014) suggests "functional gene context" beyond
the raw gene one-hot carries signal. This extends it in the two directions the
direction-of-effect literature actually credits (LoGoFunc uses STRING node2vec;
GENTLY/MissION use tissue/phenotype context):

  1. PPI   — STRING interaction partners per subunit (its "neighborhood" in the
             protein-interaction graph).
  2. tissue— per-gene RNA expression across normal tissues (Human Protein Atlas).

Each is reduced to a small per-gene embedding (PCA-8) and appended to the 82-feat
anchor. Gene-aware CV, RF + CatBoost (pass --models for more).

Data sources (fetched at runtime, cached under results/functional_gene/):
  - STRING REST API (no key): network among the 16 subunits + their top partners.
  - HPA normal_tissue.tsv (download, ~30 MB, cached).

Run from "VEP Nachr2":
    python scripts/run_tissue_ppi.py
    python scripts/run_tissue_ppi.py --models random_forest catboost xgboost --n-seeds 10
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from urllib.request import urlopen, Request

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

from vep_nachr2.data.loader import load_mutation_data
from vep_nachr2.data.reference import load_all_reference_sequences
from vep_nachr2.features.orchestrator import FeatureOrchestrator
from vep_nachr2.features.structural import load_all_pdb_resources
from vep_nachr2.features.gating import GatingExtractor
from vep_nachr2.features.allosteric_interaction import AllostericInteractionExtractor
from vep_nachr2.training.cross_validation import nested_cross_validation
from vep_nachr2.config import (
    RESULTS_DIR, DEFAULT_SEEDS, LABEL_NAMES, UNIPROT_ACCESSIONS,
)

_EFFECT_MAP = {"LOF": 0, "No net effect": 1, "GOF": 2}
CACHE_DIR = RESULTS_DIR / "functional_gene"


def full_features(df):
    refs = load_all_reference_sequences("human")
    pdb = load_all_pdb_resources()
    base, _ = FeatureOrchestrator(verbose=False).extract(df, ref_seqs=refs, use_cache=True)
    gating = GatingExtractor().extract(df, refs, pdb)
    inter = AllostericInteractionExtractor().extract(df, refs, pdb)
    X = np.hstack([base, gating, inter])
    assert X.shape[1] == 82, X.shape
    return X


# -----------------------------------------------------------------------------
# PPI (STRING)
# -----------------------------------------------------------------------------

def _string_network() -> pd.DataFrame:
    """STRING network among the 16 subunits (+ partners), cached."""
    cache = CACHE_DIR / "string_network.tsv"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        return pd.read_csv(cache, sep="\t")

    accs = [a for a in UNIPROT_ACCESSIONS.values() if a]
    url = ("https://string-db.org/api/tsv/network?"
           + "identifiers=" + "%0d".join(accs)
           + "&species=9606&required_score=400&limit=20")
    req = Request(url, headers={"User-Agent": "vep-nachr/1.0 (research)"})
    with urlopen(req, timeout=60) as r:
        df = pd.read_csv(r, sep="\t")
    df.to_csv(cache, sep="\t", index=False)
    return df


def ppi_features(df, n_pca=8):
    net = _string_network()
    genes = sorted(df["subunit"].unique())
    # build a per-gene binary vector over the union of interaction partners
    partner_of = {}
    for _, row in net.iterrows():
        a, b = row["preferredName_A"], row["preferredName_B"]
        for g in (a, b):
            partner_of.setdefault(g, set())
        if a != b:
            partner_of[a].add(b)
            partner_of[b].add(a)
    # restrict to our 16 subunits + their STRING partners that matter most
    universe = sorted({p for partners in partner_of.values() for p in partners})
    M = np.zeros((len(genes), len(universe)), dtype=np.float32)
    for i, g in enumerate(genes):
        # map gene -> STRING preferred name via UniProt accession
        acc = UNIPROT_ACCESSIONS.get(g, "")
        name = g  # STRING preferredName for nAChR subunits is the gene symbol
        partners = partner_of.get(name, set())
        for j, p in enumerate(universe):
            M[i, j] = 1.0 if p in partners else 0.0
    idx = {g: i for i, g in enumerate(genes)}
    X = np.stack([M[idx[g]] for g in df["subunit"]]).astype(np.float32)
    if X.shape[1] > n_pca:
        from sklearn.decomposition import PCA
        X = PCA(n_components=n_pca).fit_transform(X).astype(np.float32)
    return X


# -----------------------------------------------------------------------------
# tissue expression (HPA)
# -----------------------------------------------------------------------------

def _hpa_tissue() -> pd.DataFrame:
    """Human Protein Atlas normal-tissue RNA, cached."""
    cache = CACHE_DIR / "hpa_consensus_ntpm.csv"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        return pd.read_csv(cache)

    import zipfile
    import io
    url = "https://www.proteinatlas.org/download/tsv/rna_tissue_consensus.tsv.zip"
    with urlopen(Request(url, headers={"User-Agent": "vep-nachr/1.0 (research)"}), timeout=300) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
        with z.open("rna_tissue_consensus.tsv") as f:
            df = pd.read_csv(f, sep="\t")
    df.to_csv(cache, index=False)
    return df

_LEVEL = {"Not detected": 0.0, "Low": 1.0, "Medium": 2.0, "High": 3.0}


def tissue_features(df, n_pca=8):
    hpa = _hpa_tissue()
    genes = sorted(df["subunit"].unique())
    # gene (symbol) -> tissue -> expression; nTPM is continuous, log-scaled
    sub = hpa[["Gene name", "Tissue", "nTPM"]].dropna()
    sub["value"] = np.log1p(sub["nTPM"].astype(float))
    piv = sub.groupby(["Gene name", "Tissue"])["value"].max().unstack(fill_value=0.0)
    tissues = list(piv.columns)
    M = np.zeros((len(genes), len(tissues)), dtype=np.float32)
    for i, g in enumerate(genes):
        if g in piv.index:
            M[i] = piv.loc[g].values
    idx = {g: i for i, g in enumerate(genes)}
    X = np.stack([M[idx[g]] for g in df["subunit"]]).astype(np.float32)
    # normalise rows to [0,1] (a gene expressed everywhere is less informative)
    X = X / (X.max(axis=1, keepdims=True) + 1e-6)
    if X.shape[1] > n_pca:
        from sklearn.decomposition import PCA
        X = PCA(n_components=n_pca).fit_transform(X).astype(np.float32)
    return X


# -----------------------------------------------------------------------------
# evaluation
# -----------------------------------------------------------------------------

_RESULTS: list[dict] = []
_PERSEED: dict[str, list[float]] = {}


def run_cv(X, y, df, model, n_trials, n_seeds):
    cv = nested_cross_validation(
        X=X, y=y, df=df, model_name=model, n_outer_folds=5, n_trials=n_trials,
        seeds=DEFAULT_SEEDS[:n_seeds], cv_mode="standard", verbose=False,
        n_classes=3, label_names=LABEL_NAMES,
    )
    final = cv.get("final", {})
    perseed = [float(r["aggregate"]["macro_f1_mean"]) for r in cv.get("per_seed", [])]
    return final, perseed


def evaluate(X, y, df, label, n_trials, n_seeds, models):
    print(f"\n{'='*70}\n{label}  (n={len(y)}, dim={X.shape[1]})", flush=True)
    out = {}
    for m in models:
        res, perseed = run_cv(X, y, df, m, n_trials, n_seeds)
        f1 = res.get("macro_f1_mean", float("nan"))
        print(f"  [{m:22s}] macro-F1 {f1:.4f}", flush=True)
        out[m] = f1
        _RESULTS.append({
            "condition": label, "model": m, "n": len(y), "dim": X.shape[1],
            "macro_f1_mean": f1,
            "macro_f1_std": res.get("macro_f1_std", float("nan")),
            "mcc_mean": res.get("mcc_mean", float("nan")),
            "balanced_accuracy_mean": res.get("balanced_accuracy_mean", float("nan")),
        })
        _PERSEED[f"{label}|{m}"] = perseed
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-trials", type=int, default=15)
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--models", nargs="+", default=["random_forest", "catboost"])
    args = ap.parse_args()

    df = load_mutation_data(data_file="final_mapped.xlsx")
    df = df[df["effect"].isin(_EFFECT_MAP)].reset_index(drop=True)
    y = df["effect"].map(_EFFECT_MAP).values.astype(np.int64)

    X = full_features(df)
    evaluate(X, y, df, "82-feat baseline", args.n_trials, args.n_seeds, args.models)

    for name, feat_fn in [("PPI", ppi_features), ("tissue", tissue_features)]:
        try:
            f = feat_fn(df)
        except Exception as e:
            print(f"  ! {name} features failed: {e}")
            continue
        evaluate(np.hstack([X, f]), y, df, f"82 + {name}", args.n_trials, args.n_seeds, args.models)

    try:
        evaluate(np.hstack([X, ppi_features(df), tissue_features(df)]), y, df,
                 "82 + PPI + tissue", args.n_trials, args.n_seeds, args.models)
    except Exception as e:
        print(f"  ! combined failed: {e}")

    out_dir = RESULTS_DIR / "tissue_ppi"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(_RESULTS).to_csv(out_dir / "tissue_ppi_summary.csv", index=False)
    with open(out_dir / "tissue_ppi_perseed.json", "w") as f:
        json.dump(_PERSEED, f, indent=1)
    print(f"\nSaved {out_dir / 'tissue_ppi_summary.csv'}")


if __name__ == "__main__":
    main()
