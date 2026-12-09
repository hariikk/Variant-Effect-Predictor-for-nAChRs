"""
Normalize variant residue positions onto the human canonical (precursor) numbering.

Reads data/raw/final.xlsx and writes data/raw/final_mapped.xlsx — a copy in which
every row's "AA position" is rewritten to the human precursor RefSeq numbering,
regardless of the species or the numbering convention (mature vs precursor) the
source paper used.

Background
----------
The curated data is NOT in a single numbering frame:
  * some genes are recorded in *precursor* numbering (signal peptide included,
    offset 0) — these already match the RefSeq reference at the reported position;
  * other genes are recorded in *mature-protein* numbering (signal peptide
    stripped, offset = signal-peptide length, ~20-33 aa);
  * a few rows are simple data-entry typos (off by 1-5 residues).

Everything downstream keyed to position (normalized position, TM-helix, DSSP/RSA,
B-factor, pore distance) assumes precursor numbering, so the mature/typo rows were
silently ~20 residues off. This script anchors every row back onto the reference
using its wildtype amino acid, which is the one piece of ground truth the papers
report reliably.

Method (per row, in the *native* species reference):
  1. precursor : wildtype AA matches the reference at the reported position.
  2. mature    : wildtype AA matches at position + signal-peptide length.
  3. typo      : wildtype AA matches at a unique position within +/-5 (typo).
  4. isoform   : wildtype AA matches at a unique position within +15..+40
                 (data uses a non-UniProt frame, e.g. an extra pro-region).
  5. otherwise : ambiguous / no_match -> position left blank (dropped downstream).

For mouse/rat rows the resolved *native* position is then mapped onto the human
reference via the precomputed ortholog alignment
(data/raw/reference_sequences/mapping/{species}_to_human.csv).

Signal-peptide lengths are UniProt "SIGNAL" feature lengths, with two genes
(CHRNA6, CHRNB4) adjusted to the offset the curated literature actually uses.

Output columns added: "mapping_status", "original_position". The raw columns
("Species", "nAChR subunit", "AA position", ...) are preserved so the loader can
consume final_mapped.xlsx unchanged.

Usage:
    python scripts/normalize_positions.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from vep_nachr2.config import RAW_DATA_DIR, NACHR_GENES
from vep_nachr2.data.reference import (
    load_reference_sequence,
    load_ortholog_position_mapping,
    load_all_reference_sequences,
)


# Signal-peptide length (mature-protein numbering offset) per gene and species.
# Source: UniProt "SIGNAL" feature (reviewed entries). Two human genes adjusted to
# the frame the curated literature actually uses:
#   CHRNA6 : UniProt signal peptide = 25 aa, but the data's mature rows cluster at
#            +33 (an extra ~8-aa pro-region "GCVGC" is stripped by the sources).
#   CHRNB4 : UniProt signal peptide = 21 aa, but the data clusters at +26.
SIGNAL_PEPTIDE_LENGTHS = {
    "human": {
        "CHRNA1": 20, "CHRNA2": 26, "CHRNA3": 31, "CHRNA4": 26, "CHRNA5": 22,
        "CHRNA6": 33, "CHRNA7": 22, "CHRNA9": 22, "CHRNA10": 24, "CHRNB1": 23,
        "CHRNB2": 25, "CHRNB3": 21, "CHRNB4": 26, "CHRND": 21, "CHRNE": 20,
        "CHRNG": 22,
    },
    "mouse": {
        "CHRNA1": 20, "CHRNA2": 27, "CHRNA3": 25, "CHRNA4": 30, "CHRNA5": 29,
        "CHRNA6": 30, "CHRNA7": 22, "CHRNA9": 22, "CHRNA10": 24, "CHRNB1": 23,
        "CHRNB2": 25, "CHRNB3": 30, "CHRNB4": 20, "CHRND": 24, "CHRNE": 20,
        "CHRNG": 22,
    },
    "rat": {
        "CHRNA1": 20, "CHRNA2": 27, "CHRNA3": 25, "CHRNA4": 30, "CHRNA5": 27,
        "CHRNA6": 30, "CHRNA7": 22, "CHRNA9": 25, "CHRNA10": 24, "CHRNB1": 23,
        "CHRNB2": 24, "CHRNB3": 30, "CHRNB4": 20, "CHRND": 21, "CHRNE": 20,
        "CHRNG": 22,
    },
}

# Raw -> standardized column names (mirrors config.COLUMN_MAPPING, kept local so
# the script doesn't need to rename back and forth for output).
_SPECIES = "Species"
_SUBUNIT = "nAChR subunit"
_POSITION = "AA position"
_WILDTYPE = "Initial AA"
_MUTANT = "New AA"

# Manual numbering resolutions: a CSV that overrides the auto-resolver for rows
# whose frame (mature vs precursor) or position cannot be decided from the WT AA
# alone (frame_ambiguous / ambiguous / no_match). Written by hand after reading
# the source papers. Columns: gene, species, reported_position, initial_aa,
# new_aa, resolved_position, resolved_initial_aa (optional WT correction), basis,
# confidence.
RESOLUTIONS_CSV = RAW_DATA_DIR / "numbering_resolutions.csv"


def load_numbering_resolutions(path: Path) -> dict:
    """Read the manual resolution CSV -> {(gene, species, reported_pos, wt, mt):
    (resolved_position, resolved_wildtype_or_empty, basis)}."""
    overrides: dict = {}
    if not path.exists():
        return overrides
    res = pd.read_csv(path, dtype=object)
    for _, r in res.iterrows():
        gene = str(r["gene"]).strip().upper()
        sp = str(r["species"]).strip().lower()
        rep = int(float(r["reported_position"]))
        wt = str(r["initial_aa"]).strip().upper()
        mt = str(r["new_aa"]).strip().upper()
        resolved = int(float(r["resolved_position"]))
        rw = r.get("resolved_initial_aa")
        resolved_wt = "" if (pd.isna(rw) or str(rw).strip() == "") else str(rw).strip().upper()
        basis = str(r.get("basis", "") or "").strip()
        overrides[(gene, sp, rep, wt, mt)] = (resolved, resolved_wt, basis)
    return overrides


def resolve_native_position(
    ref: str, position: int, wildtype: str, sigpep: int
) -> tuple[int | None, str]:
    """Find the precursor-numbered position in `ref` for a reported variant.

    Returns (position, status). position is None for ambiguous / no-match rows.
    """
    n = len(ref)

    def matches(q: int) -> bool:
        return 1 <= q <= n and ref[q - 1].upper() == wildtype

    if matches(position):
        # If the wildtype AA also matches at the mature offset, the two frames are
        # indistinguishable from the AA alone. Flag instead of guessing precursor —
        # the paper may actually have used mature numbering.
        if matches(position + sigpep):
            return None, "frame_ambiguous"
        return position, "precursor"
    if matches(position + sigpep):
        return position + sigpep, "mature"

    # typo: unique match within +/-5 (nearest single candidate)
    small = [q for q in range(position - 5, position + 6) if q != position and matches(q)]
    if len(small) == 1:
        return small[0], "typo"
    if len(small) > 1:
        return None, "ambiguous"

    # isoform / non-standard frame: unique match within +15..+40
    large = [q for q in range(position + 15, position + 41) if matches(q)]
    if len(large) == 1:
        return large[0], "isoform"
    if len(large) > 1:
        return None, "ambiguous"

    return None, "no_match"


def _human_matches(human_ref: str, human_pos: int, wildtype: str) -> bool:
    """True if the human reference AA at `human_pos` equals the reported wildtype."""
    return 1 <= human_pos <= len(human_ref) and human_ref[human_pos - 1].upper() == wildtype


def resolve_nonhuman_position(
    native_ref: str,
    human_ref: str,
    position: int,
    wildtype: str,
    sigpep: int,
    ortholog_map: dict[int, int],
) -> tuple[int | None, str]:
    """Jointly resolve a non-human row the native-frame pass left ambiguous.

    FIX 1 for cross-species mapping. The native WT-AA anchor alone is ambiguous
    when the same AA repeats near the reported position. Here the ortholog
    alignment is a second, independent signal: every candidate native position is
    mapped to human, and candidates whose HUMAN AA at the mapped position also
    equals the reported wildtype (true for conserved residues, the common case)
    are preferred. Returns (human_pos, status); human_pos is None if still
    unresolvable.
    """
    n = len(native_ref)

    def native_matches(q: int) -> bool:
        return 1 <= q <= n and native_ref[q - 1].upper() == wildtype

    # Frame hypotheses in priority order (precursor, mature, typo, isoform),
    # deduplicated.
    hyps = [position, position + sigpep]
    hyps += [q for d in range(-5, 6) for q in (position + d,) if q != position]
    hyps += [q for d in range(15, 41) for q in (position + d,)]

    hypotheses: list[int] = []
    seen: set[int] = set()
    for q in hyps:
        if q not in seen:
            seen.add(q)
            hypotheses.append(q)

    # score 2 = human AA also matches (conserved); score 1 = native-only.
    candidates: list[tuple[int, int, int]] = []  # (score, native_pos, human_pos)
    for c in hypotheses:
        if not native_matches(c):
            continue
        h = ortholog_map.get(c)
        if h is None:
            continue
        human_matches = _human_matches(human_ref, h, wildtype)
        candidates.append((2 if human_matches else 1, c, h))

    if not candidates:
        return None, "no_match"

    # Prefer human-conserved candidates; among ties, nearest the reported position.
    best_score = max(c[0] for c in candidates)
    best = [c for c in candidates if c[0] == best_score]
    best.sort(key=lambda c: abs(c[1] - position))
    _, _, human_pos = best[0]
    return human_pos, "joint+ortholog"


def main() -> None:
    src = RAW_DATA_DIR / "final.xlsx"
    dst = RAW_DATA_DIR / "final_mapped.xlsx"

    df = pd.read_excel(src, sheet_name="unique_variants")
    print(f"Read {len(df)} rows from {src}")

    # Preserve the reported position before overwriting.
    df["original_position"] = df[_POSITION]

    ortholog = {
        sp: load_ortholog_position_mapping(sp) for sp in ("mouse", "rat")
    }
    human_refs = load_all_reference_sequences("human")

    resolutions = load_numbering_resolutions(RESOLUTIONS_CSV)

    statuses: list[str] = []
    final_positions: list[float] = []
    resolved = 0

    for index, row in df.iterrows():
        species = str(row[_SPECIES]).strip().lower()
        gene = str(row[_SUBUNIT]).strip().upper()
        position = pd.to_numeric(row[_POSITION], errors="coerce")
        wildtype = str(row[_WILDTYPE]).strip().upper()
        mutant = str(row[_MUTANT]).strip().upper() if _MUTANT in df.columns else ""

        # Manual override (checked before the auto-resolver): for rows whose frame
        # or position cannot be decided from the WT AA alone.
        if not pd.isna(position):
            key = (gene, species, int(position), wildtype, mutant)
            if key in resolutions:
                resolved_pos, resolved_wt, _basis = resolutions[key]
                final_positions.append(resolved_pos)
                statuses.append("manual_override")
                if resolved_wt:
                    df.loc[index, _WILDTYPE] = resolved_wt
                resolved += 1
                continue

        # Missing essentials -> leave blank, loader drops it downstream.
        if pd.isna(position) or not wildtype or len(wildtype) != 1:
            statuses.append("missing")
            final_positions.append(np.nan)
            continue

        position = int(position)
        try:
            native_ref = load_reference_sequence(gene, species)
        except (FileNotFoundError, ValueError):
            statuses.append("no_reference")
            final_positions.append(np.nan)
            continue

        sigpep = SIGNAL_PEPTIDE_LENGTHS.get(species, {}).get(gene)
        if sigpep is None:
            sigpep = SIGNAL_PEPTIDE_LENGTHS["human"].get(gene, 0)

        human_ref = human_refs.get(gene, "")

        if species != "human":
            # 1) resolve the native numbering frame (WT-AA anchor), then map via
            #    the ortholog alignment.
            native_pos, status = resolve_native_position(
                native_ref, position, wildtype, sigpep
            )
            if native_pos is None:
                # Fix 1: joint disambiguation (ortholog + human AA) for rows the
                # native-only anchor left ambiguous.
                human_pos, status = resolve_nonhuman_position(
                    native_ref, human_ref, position, wildtype, sigpep,
                    ortholog[species].get(gene, {}),
                )
                if human_pos is None:
                    statuses.append(status)
                    final_positions.append(np.nan)
                    continue
            else:
                human_pos = ortholog[species].get(gene, {}).get(native_pos)
                if human_pos is None:
                    statuses.append("unmapped_ortholog")
                    final_positions.append(np.nan)
                    continue
                status = f"{status}+ortholog"

            # Fix 2: flag non-equivalent variants (species AA differs from human
            # at the mapped position) — these have no well-defined human wildtype.
            if not _human_matches(human_ref, human_pos, wildtype):
                status += "+wt_mismatch"

            final_positions.append(human_pos)
            statuses.append(status)
            resolved += 1
        else:
            native_pos, status = resolve_native_position(
                native_ref, position, wildtype, sigpep
            )
            if native_pos is None:
                statuses.append(status)
                final_positions.append(np.nan)
                continue
            final_positions.append(native_pos)
            statuses.append(status)
            resolved += 1

    df["mapping_status"] = statuses
    df[_POSITION] = [np.nan if pd.isna(p) else int(p) for p in final_positions]

    df.to_excel(dst, sheet_name="unique_variants", index=False)

    n = len(df)
    dropped = n - resolved
    print(f"Wrote {dst}")
    print(f"Resolved to human precursor numbering: {resolved}/{n} "
          f"({100 * resolved / n:.1f}%)")
    print(f"Dropped (position blanked): {dropped} ({100 * dropped / n:.1f}%)")
    print("\nStatus breakdown:")
    for status, count in pd.Series(statuses).value_counts().items():
        print(f"  {status:20s} {count}")


if __name__ == "__main__":
    main()
