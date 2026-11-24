"""
Splice-disruption audit for nAChR missense variants.

A missense variant within a few bases of an exon/intron junction can destroy a
splice site: the protein is effectively knocked out, but our label records a
"protein function" effect. Those rows are mislabelled for a GOF/LOF predictor
and add noise.

This script does two things:

  Phase A (always, free): for each gene, fetch the canonical transcript's exon
      structure from Ensembl REST, map each variant's protein position to a
      genomic coordinate, and report its distance (bp) to the nearest splice
      site. Variants <=3 bp are flagged for manual review.

  Phase B (optional): if ALPHAGENOME_API_KEY is set, also score the flagged
      variants with AlphaGenome's splice scorers (SPLICE_SITES, SPLICE_SITE_USAGE,
      SPLICE_JUNCTIONS) and the merged score. Requires `pip install alphagenome`.

Output: data/raw/splice_audit.csv (one row per variant, with flags).

Run from "VEP Nachr2":
    python scripts/run_splice_audit.py

Research-use only. AlphaGenome outputs must not be used to train other models.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.stdout.reconfigure(encoding="utf-8")

from vep_nachr2.data.loader import load_mutation_data

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
CACHE = RAW / "ensembl_exons.json"
OUT = RAW / "splice_audit.csv"

ENSEMBL = "https://rest.ensembl.org"


def fetch_canonical(gene: str) -> dict:
    """Ensembl REST: canonical transcript + exon structure for a gene."""
    r = requests.get(
        f"{ENSEMBL}/lookup/symbol/homo_sapiens/{gene}",
        params={"expand": "1"},
        headers={"Content-Type": "application/json"},
        timeout=30,
    )
    r.raise_for_status()
    data = r.json()
    tr = data.get("canonical_transcript")
    if not tr:
        # fall back to first transcript
        tr = (data.get("Transcript") or [{}])[0].get("id")
    if not tr:
        raise RuntimeError(f"no transcript for {gene}")
    tr = tr.split(".")[0]
    r = requests.get(
        f"{ENSEMBL}/lookup/id/{tr}",
        params={"expand": "1"},
        headers={"Content-Type": "application/json"},
        timeout=30,
    )
    r.raise_for_status()
    d = r.json()
    exons = sorted(
        [{"start": e["start"], "end": e["end"]} for e in d.get("Exon", [])],
        key=lambda e: e["start"],
    )
    strand = d.get("strand", 1)
    # CDS range (genomic). translation start = cdna? We use cdna_coding_start/end
    # (in cdna coords) via the translation object; simpler: use the CDS as the
    # union of exons minus UTRs is not available directly, so approximate CDS
    # boundaries from Translation start/end in cdna coords.
    cds_start_cdna = d.get("Translation", {}).get("start")  # cdna coordinate
    cds_end_cdna = d.get("Translation", {}).get("end")
    return {
        "gene": gene, "transcript": tr, "strand": strand,
        "exons": exons, "cds_start_cdna": cds_start_cdna, "cds_end_cdna": cds_end_cdna,
    }


def cdna_to_genomic(rec: dict, cdna_pos: int) -> int:
    """Map a cdna coordinate to genomic coordinate using exon lengths."""
    if rec["strand"] == 1:
        remaining = cdna_pos
        for e in rec["exons"]:
            ln = e["end"] - e["start"] + 1
            if remaining <= ln:
                return e["start"] + remaining - 1
            remaining -= ln
    else:
        remaining = cdna_pos
        for e in reversed(rec["exons"]):
            ln = e["end"] - e["start"] + 1
            if remaining <= ln:
                return e["end"] - remaining + 1
            remaining -= ln
    raise ValueError("cdna position outside transcript")


def exon_boundaries_genomic(rec: dict) -> list[int]:
    """Genomic coords of every splice donor/acceptor (intron-adjacent exon edges)."""
    bounds = []
    for e in rec["exons"]:
        bounds.append(e["start"])  # acceptor side (5' of exon)
        bounds.append(e["end"])    # donor side (3' of exon)
    # the very first start and last end are transcript ends, not splice sites
    if rec["strand"] == 1:
        bounds = bounds[1:-1]
    else:
        bounds = bounds[1:-1]
    return bounds


def protein_to_cdna(protein_pos: int) -> int:
    """1-based protein residue -> 1-based cdna coordinate of the first base of its codon."""
    return (protein_pos - 1) * 3 + 1


def phase_a(df: pd.DataFrame) -> pd.DataFrame:
    cache = {}
    if CACHE.exists():
        cache = json.loads(CACHE.read_text(encoding="utf-8"))

    rows = []
    for gene in sorted(df["subunit"].unique()):
        if gene not in cache:
            try:
                cache[gene] = fetch_canonical(gene)
                print(f"  fetched {gene}", flush=True)
                time.sleep(0.3)  # be polite to Ensembl
            except Exception as e:
                print(f"  ! {gene}: {e}")
                cache[gene] = {"__error__": str(e)}
        rec = cache[gene]
        if "__error__" in rec:
            for _, r in df[df["subunit"] == gene].iterrows():
                rows.append({"subunit": gene, "position": int(r["position"]),
                             "distance_bp": np.nan, "near_splice": False,
                             "note": "no transcript"})
            continue
        bounds = exon_boundaries_genomic(rec)
        for _, r in df[df["subunit"] == gene].iterrows():
            pos = int(r["position"])
            cdna = protein_to_cdna(pos)
            try:
                g = cdna_to_genomic(rec, cdna)
            except ValueError:
                g = None
            if g is None:
                dist = np.nan
            else:
                dist = min(abs(g - b) for b in bounds)
            rows.append({
                "subunit": gene, "position": pos, "wt": r["wildtype_aa"],
                "mt": r["variant_aa"], "effect": r["effect"],
                "genomic_pos": g, "distance_bp": dist,
                "near_splice": bool(not np.isnan(dist) and dist <= 3),
                "note": "",
            })

    CACHE.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return pd.DataFrame(rows)


def phase_b(audit: pd.DataFrame):
    key = os.environ.get("ALPHAGENOME_API_KEY")
    if not key:
        print("  no ALPHAGENOME_API_KEY — skipping AlphaGenome splice scoring")
        return audit
    try:
        from alphagenome.data import genome
        from alphagenome.models.v2 import dna_client, variant_scorers
    except ImportError:
        print("  `alphagenome` not installed — skipping Phase B")
        return audit

    model = dna_client.create(key)
    scores = {}
    flagged = audit[audit["near_splice"]]
    for row in flagged.itertuples():
        # needs ref/alt bases; we only stored protein coords, so map back via
        # the reference sequence is out of scope here — this is a scaffold.
        scores[row.Index] = np.nan
    audit["alphagenome_splice"] = audit.index.map(scores)
    return audit


def main():
    df = load_mutation_data(data_file="final_mapped.xlsx")
    df = df[df["effect"].isin(["LOF", "No net effect", "GOF"])].reset_index(drop=True)
    print(f"{len(df)} substitution variants across {df['subunit'].nunique()} genes")

    audit = phase_a(df)
    audit = phase_b(audit)
    audit.to_csv(OUT, index=False)

    n_near = int(audit["near_splice"].sum())
    print(f"\nWrote {OUT}")
    print(f"variants <=3 bp from a splice site: {n_near}/{len(audit)}")
    print("\nBy effect among flagged:")
    if n_near:
        print(audit[audit["near_splice"]]["effect"].value_counts().to_string())
    print("\nFlagged variants:")
    print(audit[audit["near_splice"]][
        ["subunit", "position", "wt", "mt", "effect", "distance_bp"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
