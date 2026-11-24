"""
Family-specific models + functional gene features (GO / tissue).

Motivated by the direction-of-effect literature: the best GOF/LOF predictors are
*family-specific* (GENTLY for GABA-A, MissION for ion channels, funNCion for
Na/Ca). Our Runs 31-34 already showed the muscle subgroup (CHRND/G/E) beats the
full set; this script makes the split explicit and also tries augmenting with
per-gene functional annotations (GO terms + tissue expression) beyond gene
identity.

Modes:
    --mode family      train muscle-only and neuronal-only models, compare to full
    --mode go          add per-gene GO/tissue features to the 82-feat baseline
    --mode both        run both

Run from "VEP Nachr2":
    python scripts/run_family_and_go.py --mode both --n-seeds 10

Gene-aware CV (cv_mode="standard"), RF + CatBoost, as everywhere else.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import requests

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

MUSCLE = {"CHRNA1", "CHRNB1", "CHRND", "CHRNE", "CHRNG"}
NEURONAL = {g for g in
            {"CHRNA2", "CHRNA3", "CHRNA4", "CHRNA5", "CHRNA6", "CHRNA7",
             "CHRNA9", "CHRNA10", "CHRNB2", "CHRNB3", "CHRNB4"}}


def run_cv(X, y, df, model, n_trials, n_seeds):
    cv = nested_cross_validation(
        X=X, y=y, df=df, model_name=model, n_outer_folds=5, n_trials=n_trials,
        seeds=DEFAULT_SEEDS[:n_seeds], cv_mode="standard", verbose=False,
        n_classes=3, label_names=LABEL_NAMES,
    )
    final = cv.get("final", {})
    perseed = [float(r["aggregate"]["macro_f1_mean"]) for r in cv.get("per_seed", [])]
    return final, perseed


def full_features(df):
    refs = load_all_reference_sequences("human")
    pdb = load_all_pdb_resources()
    base, _ = FeatureOrchestrator(verbose=False).extract(df, ref_seqs=refs, use_cache=True)
    gating = GatingExtractor().extract(df, refs, pdb)
    inter = AllostericInteractionExtractor().extract(df, refs, pdb)
    X = np.hstack([base, gating, inter])
    assert X.shape[1] == 82, X.shape
    return X


def fetch_go(gene: str) -> list[str]:
    """GO biological-process terms for a gene, from UniProt (cached to disk)."""
    cache = RESULTS_DIR / "functional_gene" / "go_cache.json"
    cache.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    if gene in data:
        return data[gene]
    acc = UNIPROT_ACCESSIONS.get(gene, "")
    terms = []
    if acc:
        try:
            r = requests.get(f"https://rest.uniprot.org/uniprotkb/{acc}.json",
                             headers={"Accept": "application/json"}, timeout=30)
            r.raise_for_status()
            for ref in r.json().get("comments", []):
                if ref.get("commentType") == "FUNCTION":
                    pass
            for xref in r.json().get("uniProtKBCrossReferences", []):
                if xref.get("database") == "GO" and xref.get("properties"):
                    prop = next((p for p in xref["properties"]
                                 if p["key"] == "GoTerm"), None)
                    if prop and xref.get("id", "").startswith("GO:"):
                        terms.append(prop["value"])
            time = __import__("time"); time.sleep(0.2)
        except Exception as e:
            print(f"  ! GO fetch failed for {gene}: {e}")
    data[gene] = terms
    cache.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return terms


def go_features(df, max_terms=40, n_pca=8):
    genes = sorted(df["subunit"].unique())
    gene_terms = {g: fetch_go(g) for g in genes}
    # build a binary term-presence matrix over the most common terms
    from collections import Counter
    counts = Counter(t for g in genes for t in gene_terms[g])
    top = [t for t, _ in counts.most_common(max_terms)]
    M = np.zeros((len(genes), len(top)), dtype=np.float32)
    for i, g in enumerate(genes):
        for j, t in enumerate(top):
            M[i, j] = 1.0 if t in gene_terms[g] else 0.0
    # map to variants, then reduce
    idx = {g: i for i, g in enumerate(genes)}
    X = np.stack([M[idx[g]] for g in df["subunit"]])
    from sklearn.decomposition import PCA
    X = PCA(n_components=min(n_pca, X.shape[1])).fit_transform(X)
    return X.astype(np.float32)


_RESULTS: list[dict] = []
_PERSEED: dict[str, list[float]] = {}


def evaluate(X, y, df, label, n_trials, n_seeds, models):
    print(f"\n{'='*70}\n{label}  (n={len(y)})")
    out = {}
    for m in models:
        res, perseed = run_cv(X, y, df, m, n_trials, n_seeds)
        f1 = res.get("macro_f1_mean", float("nan"))
        print(f"  [{m:22s}] macro-F1 {f1:.4f}")
        out[m] = f1
        _RESULTS.append({
            "condition": label, "model": m, "n": len(y),
            "macro_f1_mean": f1,
            "macro_f1_std": res.get("macro_f1_std", float("nan")),
            "mcc_mean": res.get("mcc_mean", float("nan")),
            "balanced_accuracy_mean": res.get("balanced_accuracy_mean", float("nan")),
        })
        _PERSEED[f"{label}|{m}"] = perseed
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="both", choices=["family", "go", "both"])
    ap.add_argument("--n-trials", type=int, default=15)
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--models", nargs="+", default=["random_forest", "catboost"])
    args = ap.parse_args()

    df = load_mutation_data(data_file="final_mapped.xlsx")
    df = df[df["effect"].isin(_EFFECT_MAP)].reset_index(drop=True)
    y = df["effect"].map(_EFFECT_MAP).values.astype(np.int64)

    if args.mode in ("family", "both"):
        X_full = full_features(df)
        evaluate(X_full, y, df, "FULL (anchor)", args.n_trials, args.n_seeds, args.models)

        for name, genes in [("MUSCLE (A1/B1/D/E/G)", MUSCLE),
                            ("NEURONAL (A2-10/B2-4)", NEURONAL)]:
            sub = df[df["subunit"].isin(genes)].reset_index(drop=True)
            if len(sub) < 20:
                print(f"\n  {name}: too few rows ({len(sub)}), skip")
                continue
            X = full_features(sub)
            ys = sub["effect"].map(_EFFECT_MAP).values.astype(np.int64)
            evaluate(X, ys, sub, name, args.n_trials, args.n_seeds, args.models)

    if args.mode in ("go", "both"):
        X_full = full_features(df)
        X_go = go_features(df)
        evaluate(X_full, y, df, "82-FEAT BASELINE", args.n_trials, args.n_seeds, args.models)
        evaluate(np.hstack([X_full, X_go]), y, df,
                 "82 + GO/tissue", args.n_trials, args.n_seeds, args.models)

    # ── save results ──
    out_dir = RESULTS_DIR / "family_go"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(_RESULTS).to_csv(out_dir / "family_go_summary.csv", index=False)
    with open(out_dir / "family_go_perseed.json", "w") as f:
        json.dump(_PERSEED, f, indent=1)
    print(f"\nSaved {out_dir / 'family_go_summary.csv'}")


if __name__ == "__main__":
    main()
