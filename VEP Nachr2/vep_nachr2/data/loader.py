"""
Unified data loading for VEP-nAChR2 experiments.

Loads from merging_data/final_mapped.xlsx (unique_variants sheet), standardizes
columns, filters to substitutions only, and provides label encoding for 3-class
prediction. Positions are in human numbering (see scripts/normalize_positions.py).
"""

import warnings
from pathlib import Path
from typing import Optional, Literal

import numpy as np
import pandas as pd

from vep_nachr2.config import (
    RAW_DATA_DIR,
    COLUMN_MAPPING,
    REQUIRED_COLUMNS,
    LABEL_MAPPING,
    LABEL_NAMES,
    EXCLUDED_EFFECTS,
    INCLUDED_MOD_TYPES,
    NACHR_GENES,
    SPECIES_LIST,
    AMINO_ACIDS,
)


# =============================================================================
# DATA FILE PATHS
# =============================================================================

# Canonical, position-normalized source. Produced by scripts/normalize_positions.py,
# which resolves each row's native mature/precursor numbering and maps mouse/rat
# residues to their human-homologous position. Every row is human-numbered here.
FINAL_XLSX = RAW_DATA_DIR / "final_mapped.xlsx"
# CSV mirror of the same sheet, for faster reads. Regenerate with
# scripts/export_final_csv.py after re-merging; the loader falls back to XLSX
# if this file is absent.
FINAL_CSV = RAW_DATA_DIR / "final_mapped.csv"


# =============================================================================
# MAIN LOADING FUNCTION
# =============================================================================

def load_mutation_data(
    source: Literal["final", "unique_variants"] = "unique_variants",
    species: Optional[list[str]] = None,
    subunits: Optional[list[str]] = None,
    effects: Optional[list[str]] = None,
    drop_ambiguous: bool = True,
    substitutions_only: bool = True,
    data_file: Optional[str] = None,
    dedupe: bool = False,
) -> pd.DataFrame:
    """
    Load nAChR mutation data from final_mapped.xlsx (human-numbered positions).

    Parameters
    ----------
    source : str
        Sheet to load: 'unique_variants' (842 variants, recommended) or 'final' (all_variants).
    species : list[str], optional
        Filter to specific species (e.g., ['human']).
    subunits : list[str], optional
        Filter to specific subunit genes (e.g., ['CHRNA7', 'CHRNA4']).
    effects : list[str], optional
        Filter to specific effects (e.g., ['GOF', 'LOF']).
    drop_ambiguous : bool
        If True, drop rows with ambiguous effect labels (LOF/GOF). Default True.
    substitutions_only : bool
        If True, keep only substitution mutations. Default True.

    Returns
    -------
    pd.DataFrame
        Cleaned mutation data with standardized column names and integer labels.

    Examples
    --------
    >>> df = load_mutation_data()  # 842 unique substitution variants
    >>> df = load_mutation_data(species=['human'], subunits=['CHRNA7'])
    >>> df = load_mutation_data(effects=['GOF', 'LOF'])  # binary subset
    """
    data_path = RAW_DATA_DIR / data_file if data_file else FINAL_XLSX
    use_csv = data_file is None and source == "unique_variants" and FINAL_CSV.exists()

    if not use_csv and not data_path.exists():
        raise FileNotFoundError(
            f"Data file not found: {data_path}\n"
            "Run scripts/normalize_positions.py to produce data/raw/final_mapped.xlsx"
        )

    # Select sheet
    if source == "unique_variants":
        sheet = "unique_variants"
    else:
        sheet = "all_variants"

    if use_csv:
        df = pd.read_csv(FINAL_CSV)
        print(f"Loaded {len(df)} rows from final_mapped.csv")
    else:
        df = pd.read_excel(data_path, sheet_name=sheet)
        print(f"Loaded {len(df)} rows from sheet '{sheet}'")
    initial_n = len(df)

    # Standardize column names
    df = df.rename(columns=COLUMN_MAPPING)

    # Ensure required columns exist
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        available = list(df.columns)
        for req in missing:
            candidates = [c for c in available if req.lower() in c.lower()]
            if candidates:
                print(f"  Hint: '{req}' not found. Did you mean {candidates}?")
        raise ValueError(
            f"Missing required columns: {missing}\nAvailable columns: {available}"
        )

    # ── Clean species names ──
    df["species"] = df["species"].astype(str).str.strip().str.lower()
    # .astype(str) turns a true NaN into the literal string "nan"; restore it to
    # NaN so dropna(subset=["species"]) below actually removes the phantom row.
    df.loc[df["species"].isin(["nan", "none", "null", ""]), "species"] = np.nan

    # ── Clean subunit names (uppercase, strip whitespace) ──
    df["subunit"] = df["subunit"].astype(str).str.strip().str.upper()
    # Handle common variations
    df["subunit"] = df["subunit"].replace({
        "NACHR": "",  # remove prefix if present
    })
    # Validate against known genes
    unknown_genes = set(df["subunit"].unique()) - set(NACHR_GENES)
    if unknown_genes:
        warnings.warn(f"Unknown gene names found: {unknown_genes}")

    # ── Clean modification type ──
    if "modification_type" in df.columns:
        df["modification_type"] = (
            df["modification_type"].astype(str).str.strip()
        )

    # ── Clean AA codes ──
    for col in ["wildtype_aa", "variant_aa"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.upper()
            # Replace empty strings with NaN
            df[col] = df[col].replace("", np.nan)

    # ── Clean position ──
    if "position" in df.columns:
        df["position"] = pd.to_numeric(df["position"], errors="coerce")

    # ── Clean effect labels ──
    df["effect"] = df["effect"].astype(str).str.strip()

    # ── Drop ambiguous effect labels (LOF/GOF) ──
    if drop_ambiguous:
        before = len(df)
        df = df[~df["effect"].isin(EXCLUDED_EFFECTS)]
        dropped = before - len(df)
        if dropped:
            print(f"Dropped {dropped} rows with ambiguous effect (LOF/GOF)")

    # ── Filter to substitutions only ──
    if substitutions_only and "modification_type" in df.columns:
        before = len(df)
        df = df[df["modification_type"].isin(INCLUDED_MOD_TYPES)]
        dropped = before - len(df)
        if dropped:
            print(f"Filtered to substitutions: dropped {dropped} non-substitution rows")

    # ── Drop rows with missing essential values ──
    essential = ["species", "subunit", "position", "wildtype_aa", "variant_aa", "effect"]
    before = len(df)
    df = df.dropna(subset=essential)
    dropped = before - len(df)
    if dropped:
        warnings.warn(f"Dropped {dropped} rows with missing essential values")

    # ── Convert position to int ──
    df["position"] = df["position"].astype(int)

    # ── Cross-species positions are already human-numbered ──
    # `final_mapped.xlsx` (scripts/normalize_positions.py) resolves each row's
    # native mature/precursor numbering and maps mouse/rat residues to their human
    # homolog BEFORE this loader runs. Do not re-map here: the old in-loader
    # ortholog remap looked mature-numbered positions up directly against a
    # precursor-based mapping and landed ~75% of non-human rows on the wrong human
    # residue. There is a single mapping path now, upstream of this function.

    # ── Validate amino acid codes ──
    valid_aa = set(AMINO_ACIDS)

    def is_valid_aa(aa):
        if pd.isna(aa):
            return False
        aa = str(aa).strip().upper()
        return len(aa) == 1 and aa in valid_aa

    before = len(df)
    df = df[df["wildtype_aa"].apply(is_valid_aa) & df["variant_aa"].apply(is_valid_aa)]
    dropped = before - len(df)
    if dropped:
        warnings.warn(f"Dropped {dropped} rows with invalid amino acid codes")

    # ── Drop variants with position outside the human reference length ──
    # Some rows carry data-entry errors (e.g. CHRNA1 p=1314, CHRNE p=-8) that
    # yield garbage normalized-position values and unmappable structural features.
    # Positions are now all in human numbering (non-human rows were remapped
    # above), so this check applies uniformly to every species.
    try:
        from vep_nachr2.data.reference import load_all_reference_sequences
        _human_ref = load_all_reference_sequences("human")

        def _position_in_range(row) -> bool:
            gene = str(row["subunit"]).upper()
            ref_len = len(_human_ref.get(gene, ""))
            if ref_len == 0:
                return True  # no reference available; leave the row alone
            return 1 <= int(row["position"]) <= ref_len

        before = len(df)
        df = df[df.apply(_position_in_range, axis=1)]
        dropped = before - len(df)
        if dropped:
            warnings.warn(f"Dropped {dropped} rows with position outside human reference length")

        # ── Safety net: verify the wildtype AA against the reference ──
        # The mapping stage (scripts/normalize_positions.py) already anchors every
        # row's position on its wildtype AA, so a HUMAN row whose wildtype does not
        # equal the reference at its final position indicates a data error that
        # slipped in after mapping. Non-human rows may legitimately differ (the
        # source species' AA at a non-conserved position), so they are excluded
        # from this assertion. Warn only — do not drop — so counts stay stable.
        def _wildtype_matches(row) -> bool:
            if str(row["species"]).lower() != "human":
                return True
            gene = str(row["subunit"]).upper()
            ref = _human_ref.get(gene, "")
            pos = int(row["position"])
            if not ref or not (1 <= pos <= len(ref)):
                return True  # no reference to check against
            return ref[pos - 1].upper() == str(row["wildtype_aa"]).strip().upper()

        human = df[df["species"].str.lower() == "human"]
        if len(human):
            mismatches = human[~human.apply(_wildtype_matches, axis=1)]
            if len(mismatches):
                warnings.warn(
                    f"{len(mismatches)} human rows have a wildtype AA that does not "
                    f"match the reference at the recorded position (data error?):\n"
                    + mismatches[["subunit", "position", "wildtype_aa", "variant_aa", "effect"]]
                      .to_string(index=False)
                )
    except Exception:
        pass

    # ── Apply user filters ──
    if species is not None:
        species_lower = [s.lower() for s in species]
        df = df[df["species"].str.lower().isin(species_lower)]

    if subunits is not None:
        subunits_upper = [s.upper() for s in subunits]
        df = df[df["subunit"].str.upper().isin(subunits_upper)]

    if effects is not None:
        df = df[df["effect"].isin(effects)]

    # ── Optional: collapse duplicate variants / drop label-conflicting ones ──
    if dedupe:
        before = len(df)
        df, conflicts = dedupe_variants(df.reset_index(drop=True))
        df.attrs["dedupe_conflicts"] = conflicts
        print(f"Dedupe: {before} -> {len(df)} rows "
              f"({len(conflicts)} rows dropped as within-species label conflicts)")

    # ── Reset index ──
    df = df.reset_index(drop=True)

    # Report final stats
    print(f"Final dataset: {len(df)} variants")
    print(f"  Species: {dict(df['species'].value_counts())}")
    print(f"  Effects: {dict(df['effect'].value_counts())}")
    print(f"  Unique genes: {sorted(df['subunit'].unique())}")

    return df


# =============================================================================
# LABEL ENCODING
# =============================================================================

def encode_labels(effects) -> np.ndarray:
    """Convert effect strings to integer labels (0=LOF, 1=NNE, 2=GOF).

    Parameters
    ----------
    effects : pd.Series or pd.DataFrame
        Series of effect strings, or DataFrame with 'effect' column.

    Returns
    -------
    np.ndarray
        Integer label array.
    """
    if isinstance(effects, pd.DataFrame):
        effects = effects["effect"]
    return effects.replace(LABEL_MAPPING).infer_objects(copy=False).values.astype(np.int64)


def decode_labels(labels: np.ndarray) -> list[str]:
    """Convert integer labels back to effect strings."""
    return [LABEL_NAMES[int(l)] for l in labels]


def get_label_distribution(df: pd.DataFrame) -> dict:
    """Get label distribution with percentages."""
    counts = df["effect"].value_counts()
    total = len(df)
    return {
        effect: {"count": count, "pct": round(100 * count / total, 1)}
        for effect, count in counts.items()
    }


# =============================================================================
# DATASET CONVENIENCE FUNCTIONS
# =============================================================================

def get_dataset(
    name: str = "full",
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Get a ready-to-use dataset.

    Predefined configurations:
    - 'full': All species, all genes, all 3 effects
    - 'human': Human only, all genes
    - 'human_binary': Human only, GOF vs LOF (drop NNE)
    - 'alpha7': CHRNA7 only (largest single gene)
    - 'muscle': Muscle-type genes only (CHRNA1, CHRNB1, CHRND, CHRNE, CHRNG)

    Parameters
    ----------
    name : str
        Dataset configuration name.

    Returns
    -------
    X : np.ndarray (placeholder — call orchestrator separately)
    y : np.ndarray
    metadata : pd.DataFrame
    """
    configs = {
        "full": {},
        "human": {"species": ["human"]},
        "human_binary": {"species": ["human"], "effects": ["GOF", "LOF"]},
        "mouse": {"species": ["mouse"]},
        "rat": {"species": ["rat"]},
        "alpha7": {"subunits": ["CHRNA7"]},
        "muscle": {"subunits": ["CHRNA1", "CHRNB1", "CHRND", "CHRNE", "CHRNG"]},
    }

    if name not in configs:
        raise ValueError(f"Unknown dataset: {name}. Available: {list(configs.keys())}")

    config = configs[name]
    df = load_mutation_data(**config)
    y = encode_labels(df["effect"])

    # Placeholder X — actual features computed by orchestrator
    X = np.zeros((len(df), 1))

    return X, y, df


# =============================================================================
# GROUP KEYS (for StratifiedGroupKFold)
# =============================================================================

import hashlib


def make_subunit_group_key(df: pd.DataFrame) -> np.ndarray:
    """Group key by subunit gene (for leave-one-subunit-out CV).

    This ensures no gene's variants leak across train/test folds.
    """
    keys = df["subunit"].astype(str)
    return np.array([
        hashlib.sha1(k.encode("utf-8")).hexdigest() for k in keys.values
    ])


def make_position_group_key(df: pd.DataFrame) -> np.ndarray:
    """Group key by species + subunit + position."""
    keys = (
        df["species"].astype(str) + "|"
        + df["subunit"].astype(str) + "|"
        + df["position"].astype(str)
    )
    return np.array([
        hashlib.sha1(k.encode("utf-8")).hexdigest() for k in keys.values
    ])


_VARIANT_KEY = ["subunit", "position", "wildtype_aa", "variant_aa"]


def _pmid_tokens(value) -> list[str]:
    """All PMIDs in a cell ('123; 456' -> ['123','456']); [] for NaN/0/empty."""
    import re
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    return [t for t in re.findall(r"\d{5,9}", str(value))]


def make_paper_group_key(df: pd.DataFrame) -> np.ndarray:
    """Paper-level group key for leakage-free CV.

    Connected components over two relations: (1) rows that cite the same PMID
    (multi-PMID cells link every PMID they list) and (2) rows that describe the
    same variant (subunit, position, wt, mt) across any species. Everything in
    one component stays on one side of every train/test split, so a model can
    never be rewarded for recognising a paper's labelling habits or a duplicate
    row of the very variant it is tested on.
    """
    n = len(df)
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    first: dict = {}
    pm = df["pmid"].tolist() if "pmid" in df.columns else [None] * n
    vk = list(zip(*[df[c].tolist() for c in _VARIANT_KEY]))
    for i in range(n):
        tags = [("p", t) for t in _pmid_tokens(pm[i])] + [("k", vk[i])]
        for tag in tags:
            if tag in first:
                ra, rb = find(first[tag]), find(i)
                if ra != rb:
                    parent[ra] = rb
            else:
                first[tag] = i
    roots = np.array([find(i) for i in range(n)])
    return np.array([hashlib.sha1(f"paper|{r}".encode()).hexdigest() for r in roots])


def dedupe_variants(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collapse duplicate (species, gene, pos, wt, mt) rows.

    - identical labels -> keep one row, union the PMIDs (n_rows_merged updated)
    - conflicting labels within a species -> drop ALL rows of that key (no
      defensible label) and return them for manual review
    Cross-species duplicates are kept (different experiments; the paper group
    key still keeps them on the same CV side).

    Returns (deduped_df, conflicts_df).
    """
    key = ["species"] + _VARIANT_KEY
    df = df.copy()
    keep, conflicts = [], []
    for _, g in df.groupby(key, sort=False):
        if len(g) == 1:
            keep.append(g.index[0])
        elif g["effect"].nunique() > 1:
            conflicts.append(g)
        else:
            i = g.index[0]
            toks = sorted({t for v in g["pmid"] for t in _pmid_tokens(v)})
            if toks:
                df.at[i, "pmid"] = "; ".join(toks)
            if "n_rows_merged" in df.columns:
                df.at[i, "n_rows_merged"] = int(
                    pd.to_numeric(g["n_rows_merged"], errors="coerce").fillna(1).sum()
                )
            keep.append(i)
    out = df.loc[sorted(keep)].reset_index(drop=True)
    conf = pd.concat(conflicts) if conflicts else df.iloc[0:0]
    return out, conf


def make_full_group_key(df: pd.DataFrame) -> np.ndarray:
    """Group key by species + subunit + position + PMID."""
    pmid_col = "pmid" if "pmid" in df.columns else "Reference(PMID)"
    keys = (
        df["species"].astype(str) + "|"
        + df["subunit"].astype(str) + "|"
        + df["position"].astype(str) + "|"
        + df[pmid_col].astype(str)
    )
    return np.array([
        hashlib.sha1(k.encode("utf-8")).hexdigest() for k in keys.values
    ])
