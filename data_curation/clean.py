"""
clean.py — nAChR mutation-data curation pipeline.

Reads the three hand-curated source workbooks from raw/, combines them,
removes duplicates, then routes every row into exactly one of three buckets:

    cleaned/single_substitutions.xlsx   → usable for the VEP model
    excluded/multi_mutation.xlsx        → double/triple mutants (kept for later)
    excluded/other_non_substitution.xlsx→ indels, stops, frameshifts, junk rows

Run from anywhere:
    python data_curation/clean.py

Inputs (raw/):
    human_batch1.xlsx   (was nachr_db_manual.xlsx)
    human_batch2.xlsx   (was human_manual2.xlsx)
    mouse.xlsx          (was mouse_data_manual.xlsx)

Outputs (raw/, cleaned/, excluded/): see the docstring of `main()`.

A "single mutation" row must satisfy ALL of:
  - Modification type is a substitution
  - AA position parses as a positive integer (no ranges, no separators)
  - Initial AA and New AA are each exactly one valid amino-acid letter
Anything else is diverted, never silently dropped.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

CURATION_DIR = Path(__file__).resolve().parent
RAW_DIR = CURATION_DIR / "raw"
CLEANED_DIR = CURATION_DIR / "cleaned"
EXCLUDED_DIR = CURATION_DIR / "excluded"

# source name -> filename, and the priority used to pick a representative row
# when the same variant appears in several files (lower = preferred).
SOURCES = {
    "human_batch1": "human_batch1.xlsx",
    "human_batch2": "human_batch2.xlsx",
    "mouse": "mouse.xlsx",
}
SOURCE_PRIORITY = {"human_batch1": 0, "human_batch2": 1, "mouse": 2}

AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")
# Normalised (uppercase) → canonical spelling used by the model config.
CANONICAL_EFFECTS = {
    "LOF": "LOF",
    "GOF": "GOF",
    "NO NET EFFECT": "No net effect",
    "LOF/GOF": "LOF/GOF",
    "GOF/LOF": "LOF/GOF",
}
# A variant reported as BOTH gain- and loss-of-function in the literature has no
# single label; the model cannot learn from it, so it is diverted, not trained on.
AMBIGUOUS_EFFECTS = {"LOF/GOF"}
SEPARATOR_RE = re.compile(r"[/,;|+]")
JUNK_COLUMNS = {"Unnamed: 14"}

# Dedupe key, as requested: gene + position + initial AA + new AA + effect.
DEDUPE_COLUMNS = ["nAChR subunit", "AA position", "Initial AA", "New AA", "Effect"]


# -----------------------------------------------------------------------------
# helpers
# -----------------------------------------------------------------------------

def _norm_text(value) -> str:
    """Strip + uppercase a cell for comparison keys (NaN -> '')."""
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value).strip()).upper()


def _norm_pmid(value) -> str:
    if pd.isna(value):
        return ""
    s = str(value).strip()
    return re.sub(r"\.0$", "", s)


def _norm_doi(value) -> str:
    """Lowercase and strip the resolver prefix (https://doi.org/…) to bare DOI."""
    if pd.isna(value):
        return ""
    s = str(value).strip().lower()
    return re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", s)


def _read_source(name: str, filename: str) -> pd.DataFrame:
    path = RAW_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing source workbook: {path}")
    df = pd.read_excel(path, dtype=object)
    df = df.drop(columns=[c for c in df.columns if c in JUNK_COLUMNS], errors="ignore")
    # The hand-curated workbooks misspell this header.
    df = df.rename(columns={"Speices": "Species"})
    df["source_file"] = name
    df["source_row"] = range(2, 2 + len(df))  # Excel row number (header = row 1)
    return df


def _strip_cells(df: pd.DataFrame) -> pd.DataFrame:
    """Trim text cells; leave numeric cells untouched."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].map(
                lambda v: v.strip() if isinstance(v, str) else v
            )
    return out


def _dedupe_key(df: pd.DataFrame) -> pd.Series:
    parts = [df[c].map(_norm_text) for c in DEDUPE_COLUMNS]
    return pd.concat(parts, axis=1).agg("|".join, axis=1)


def _classify(row) -> tuple[str, str]:
    """Return (bucket, reason) for one row."""
    mod = _norm_text(row.get("Modification type"))
    position = "" if pd.isna(row.get("AA position")) else str(row.get("AA position")).strip()
    initial = _norm_text(row.get("Initial AA"))
    new = _norm_text(row.get("New AA"))

    if mod and mod != "SUBSTITUTION":
        return "other", f"modification type = {mod}"

    # Any separator in any of the three mutation columns means the row describes
    # more than one substitution at once (132/133/134, 272/214, 428, 432, 436...).
    if any(SEPARATOR_RE.search(x) for x in (position, initial, new)):
        return "multi", "multiple positions / amino acids in one row"

    if not position:
        return "other", "missing position"
    try:
        pos_int = int(float(position))
    except (TypeError, ValueError):
        return "other", f"non-numeric position '{position}'"

    if initial and initial not in AMINO_ACIDS:
        return "other", f"invalid initial AA '{initial}'"
    if new not in AMINO_ACIDS:
        return "other", f"invalid/missing new AA '{new}'"
    if pos_int < 1:
        return "other", f"position out of range '{position}'"

    return "single", ""


# -----------------------------------------------------------------------------
# pipeline
# -----------------------------------------------------------------------------

def build_combined() -> pd.DataFrame:
    """Concatenate the three workbooks and drop duplicate variants.

    Duplicate = same gene + AA position + initial AA + new AA + effect
    (case/whitespace-insensitive). Where duplicates came from several files,
    the row marked `Correct? = Yes` from the highest-priority source is kept,
    and the lost provenance is recorded in `duplicate_sources` / `n_sources`.
    """
    frames = [_read_source(name, fname) for name, fname in SOURCES.items()]
    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined = _strip_cells(combined)

    combined["__key"] = _dedupe_key(combined)
    # group metadata (before dropping duplicates)
    counts = combined.groupby("__key")["source_file"].agg(
        lambda s: ", ".join(sorted(set(s)))
    )
    n_sources = combined.groupby("__key")["source_file"].nunique()

    combined["__correct"] = (
        combined["Correct?"].map(_norm_text) == "YES"
    ).astype(int)
    combined["__prio"] = combined["source_file"].map(SOURCE_PRIORITY).fillna(99)

    ordered = combined.sort_values(["__correct", "__prio"], ascending=[False, True])
    deduped = ordered.drop_duplicates(subset="__key", keep="first").copy()

    deduped["duplicate_sources"] = deduped["__key"].map(counts)
    deduped["n_sources"] = deduped["__key"].map(n_sources)

    # Tidy: restore source order, drop helper columns.
    deduped = deduped.drop(columns=["__key", "__correct", "__prio"])
    deduped = deduped.reset_index(drop=True)

    n_dupes = len(combined) - len(deduped)
    print(
        f"Combined {len(combined)} rows from {len(frames)} files "
        f"→ {len(deduped)} unique variants ({n_dupes} duplicates removed)"
    )
    return deduped


def split_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Route each row to single / multi / other."""
    buckets = df.apply(_classify, axis=1, result_type="expand")
    df = df.copy()
    df["bucket"] = buckets[0]
    df["bucket_reason"] = buckets[1]

    single = df[df["bucket"] == "single"].drop(columns=["bucket", "bucket_reason"])
    multi = df[df["bucket"] == "multi"]
    other = df[df["bucket"] == "other"]
    return single.reset_index(drop=True), multi.reset_index(drop=True), other.reset_index(drop=True)


def split_effect_conflicts(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate variants that carry contradictory effect labels.

    Two rows are the *same variant* for this check when species, gene, position
    and both amino acids match. If they disagree on Effect (LOF vs GOF, LOF vs
    No net effect, ...), no single label is trustworthy: the literature may be
    genuinely context-dependent, or one curation batch has an error. Keep them
    for review rather than letting the model learn both.
    """
    key_cols = ["Species", "nAChR subunit", "AA position", "Initial AA", "New AA"]
    keys = df[key_cols].astype(str).agg("|".join, axis=1)
    tmp = df.assign(_key=keys)
    counts = tmp.groupby("_key")["Effect"].nunique()
    bad = counts[counts > 1].index

    if len(bad) == 0:
        return df.reset_index(drop=True), df.iloc[0:0].copy()

    labels = tmp[tmp["_key"].isin(bad)].groupby("_key")["Effect"].agg(
        lambda s: " / ".join(sorted(set(s)))
    )
    conflicts = tmp[tmp["_key"].isin(bad)].copy()
    conflicts["conflict_effects"] = conflicts["_key"].map(labels)
    conflicts["n_distinct_effects"] = conflicts["_key"].map(counts)
    conflicts = conflicts.drop(columns=["_key"]).sort_values(key_cols).reset_index(drop=True)

    kept = tmp[~tmp["_key"].isin(bad)].drop(columns=["_key"]).reset_index(drop=True)
    return kept, conflicts


def _normalise_clean(single: pd.DataFrame) -> pd.DataFrame:
    """Apply the standardisations the model expects to the usable rows."""
    out = single.copy()
    out["Species"] = out["Species"].map(_norm_text).str.title()
    out["nAChR subunit"] = out["nAChR subunit"].map(_norm_text)
    out["Modification type"] = out["Modification type"].map(_norm_text).str.title()
    out["Initial AA"] = out["Initial AA"].map(_norm_text)
    out["New AA"] = out["New AA"].map(_norm_text)
    eff = out["Effect"].map(_norm_text)
    out["Effect"] = eff.map(lambda e: CANONICAL_EFFECTS.get(e, e))
    out["AA position"] = out["AA position"].map(
        lambda v: int(float(v)) if not pd.isna(v) else v
    )
    out["Reference(PMID)"] = out["Reference(PMID)"].map(_norm_pmid)
    out["DOI"] = out["DOI"].map(_norm_doi)
    out["review_flag"] = out["Correct?"].map(
        lambda v: "CHECK" if _norm_text(v) == "CHECK" else ""
    )
    # Column order: identity → mutation → effect → provenance → rest
    first = [
        "Species", "nAChR subunit", "Modification type", "AA position",
        "Initial AA", "New AA", "Effect", "Reference(PMID)", "DOI",
        "Measuring Technique", "Pathology", "source_file", "source_row",
    ]
    cols = [c for c in first if c in out.columns] + [
        c for c in out.columns if c not in first
    ]
    return out[cols]


def main():
    CLEANED_DIR.mkdir(parents=True, exist_ok=True)
    EXCLUDED_DIR.mkdir(parents=True, exist_ok=True)

    combined = build_combined()
    combined.to_excel(RAW_DIR / "combined_raw_deduplicated.xlsx", index=False)
    print(f"  wrote {RAW_DIR / 'combined_raw_deduplicated.xlsx'}")

    single, multi, other = split_rows(combined)
    single_out = _normalise_clean(single)

    ambiguous = single_out[single_out["Effect"].isin(AMBIGUOUS_EFFECTS)].copy()
    single_out = single_out[~single_out["Effect"].isin(AMBIGUOUS_EFFECTS)].reset_index(drop=True)

    single_out, conflicts = split_effect_conflicts(single_out)

    single_out.to_excel(CLEANED_DIR / "single_substitutions.xlsx", index=False)
    multi.to_excel(EXCLUDED_DIR / "multi_mutation.xlsx", index=False)
    other.to_excel(EXCLUDED_DIR / "other_non_substitution.xlsx", index=False)
    ambiguous.to_excel(EXCLUDED_DIR / "ambiguous_effect.xlsx", index=False)
    conflicts.to_excel(EXCLUDED_DIR / "effect_conflict.xlsx", index=False)

    print(f"\nRouting (from {len(combined)} unique variants):")
    print(f"  single substitutions      {len(single_out):5d}  → cleaned/single_substitutions.xlsx")
    print(f"  multi mutations           {len(multi):5d}  → excluded/multi_mutation.xlsx")
    print(f"  other non-substitution    {len(other):5d}  → excluded/other_non_substitution.xlsx")
    print(f"  ambiguous effect LOF/GOF  {len(ambiguous):5d}  → excluded/ambiguous_effect.xlsx")
    print(f"  contradictory effect      {len(conflicts):5d}  → excluded/effect_conflict.xlsx "
          f"({conflicts[['Species', 'nAChR subunit', 'AA position', 'Initial AA', 'New AA']].drop_duplicates().shape[0] if len(conflicts) else 0} variants)")

    if len(multi):
        print("\n  Multi-mutation rows:")
        for _, r in multi.iterrows():
            print(
                f"    {_norm_text(r['nAChR subunit']):8s} "
                f"{str(r['AA position']).strip():14s} "
                f"{str(r['Initial AA']).strip():10s} → "
                f"{str(r['New AA']).strip():10s} {_norm_text(r['Effect'])}"
            )

    if len(other):
        reasons = other["bucket_reason"].value_counts()
        print("\n  Non-substitution rows by reason:")
        for reason, n in reasons.items():
            print(f"    {n:5d}  {reason}")

    # Sanity report on the cleaned set
    if len(single_out):
        print("\n  Clean set composition:")
        print(f"    species: {single_out['Species'].value_counts().to_dict()}")
        print(f"    effects: {single_out['Effect'].value_counts().to_dict()}")
        print(f"    genes:   {single_out['nAChR subunit'].nunique()}")
        check = (single_out["review_flag"] == "CHECK").sum()
        if check:
            print(f"    rows flagged Correct?=CHECK: {check}")

    return single_out, multi, other


if __name__ == "__main__":
    main()
