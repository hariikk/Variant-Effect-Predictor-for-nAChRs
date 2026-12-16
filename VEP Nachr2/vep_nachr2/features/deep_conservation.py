"""
Deep ortholog + paralog conservation features (Ensembl Compara alignments).

Why: the original ``conservation`` group only sees human/mouse/rat orthologs (near-identical),
so it carries almost no constraint information. Here every CHRN gene gets
  * ~150-250 vertebrate orthologs (primates -> fish) aligned to the human protein, and
  * ~45 cys-loop paralogs (other CHRN subunits, GABA-A/GlyR/5-HT3 ...) aligned to the human protein.
Alignments come from ``scripts/fetch_ensembl_homologs.py`` (data/raw/conservation/*.json).

Everything is a property of the *position* (and the wt/mt residue pair), computed from sequences only.
No labels are used, so the block is leakage-free by construction.

Features (per variant), orthologs (prefix ``orth_``) and paralogs (prefix ``par_``):
  f_wt, f_mt      weighted frequency of the wild-type / mutant residue in the alignment column
  entropy         normalised Shannon entropy of the column (0 = invariant, 1 = uniform)
  logodds         log((f_mt+eps)/(f_wt+eps))
  blosum_prof     expected BLOSUM62(a, mt) over the column (how compatible the mutant is with the family)
  gap             fraction of homologs with a gap at the position
plus orth_deep_f_wt / orth_deep_f_mt (non-mammal orthologs only), orth_win_cons / par_win_cons
(mean column conservation in a +-4 window), orth_neff (log effective number of sequences).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import numpy as np

from vep_nachr2.config import AMINO_ACIDS, REFERENCE_SEQ_DIR

RAW = Path(__file__).resolve().parents[2] / "data" / "raw" / "conservation"
_MAMMAL = {"Homininae", "Hominidae", "Catarrhini", "Simiiformes", "Haplorrhini", "Primates",
           "Euarchontoglires", "Boreoeutheria", "Eutheria", "Theria", "Mammalia"}
_AA = list("ACDEFGHIKLMNPQRSTVWY")
_AAI = {a: i for i, a in enumerate(_AA)}

FEATURE_NAMES = [
    "orth_f_wt", "orth_f_mt", "orth_entropy", "orth_logodds", "orth_blosum_prof", "orth_gap",
    "orth_deep_f_wt", "orth_deep_f_mt", "orth_win_cons", "orth_neff",
    "par_f_wt", "par_f_mt", "par_entropy", "par_logodds", "par_blosum_prof", "par_gap", "par_win_cons",
]
ORTH_COLS = list(range(0, 10))
PAR_COLS = list(range(10, 17))


def _blosum() -> np.ndarray:
    from Bio.Align import substitution_matrices
    m = substitution_matrices.load("BLOSUM62")
    B = np.zeros((20, 20))
    for a in _AA:
        for b in _AA:
            B[_AAI[a], _AAI[b]] = m[a][b]
    return B


def _read_fasta(path: Path) -> str:
    return "".join(l.strip() for l in path.read_text().splitlines() if not l.startswith(">")).upper()


def _map_ref_to_ens(ref: str, ens: str) -> np.ndarray:
    """1-based ref position -> 0-based index into ens (or -1)."""
    from Bio import Align
    al = Align.PairwiseAligner()
    al.mode = "global"
    al.match_score, al.mismatch_score = 2, -1
    al.open_gap_score, al.extend_gap_score = -6, -0.5
    aln = al.align(ref, ens)[0]
    out = -np.ones(len(ref) + 1, dtype=int)
    for (r0, r1), (e0, e1) in zip(*aln.aligned):
        for k in range(r1 - r0):
            out[r0 + k + 1] = e0 + k
    return out


def _columns(homologies: list, ens_len: int, keep=None):
    """-> (M[n,L] int8 AA index or -1 for gap/X, ids[n], deep[n] bool, perc_id[n])."""
    rows, deep, pid = [], [], []
    for h in homologies:
        if keep is not None and not keep(h):
            continue
        s, t = h["source"]["align_seq"], h["target"]["align_seq"]
        col = -np.ones(ens_len, dtype=np.int8)
        k = 0
        for a, b in zip(s, t):
            if a == "-":
                continue
            if k >= ens_len:
                break
            col[k] = _AAI.get(b, -1)
            k += 1
        # coverage filter: drop very partial hits
        if (col >= 0).mean() < 0.4:
            continue
        rows.append(col)
        deep.append(h.get("taxonomy_level") not in _MAMMAL)
        pid.append(float(h["target"].get("perc_id") or 0))
    if not rows:
        return np.zeros((0, ens_len), np.int8), np.zeros(0, bool), np.zeros(0)
    return np.vstack(rows), np.array(deep), np.array(pid)


def _henikoff(M: np.ndarray) -> np.ndarray:
    n, L = M.shape
    w = np.zeros(n)
    for j in range(L):
        c = M[:, j]
        ok = c >= 0
        if ok.sum() == 0:
            continue
        counts = np.bincount(c[ok], minlength=20)
        r = (counts > 0).sum()
        w[ok] += 1.0 / (r * counts[c[ok]])
    w = np.where(w > 0, w, w[w > 0].mean() if (w > 0).any() else 1.0)
    return w / w.sum() * n


def _profile(M: np.ndarray, w: np.ndarray, pseudo: float = 0.5):
    """-> freq[L,20], gap[L], neff[L]. Pseudocount spread uniformly; weights w."""
    n, L = M.shape
    freq = np.zeros((L, 20))
    tot = np.zeros(L)
    for a in range(20):
        freq[:, a] = ((M == a) * w[:, None]).sum(0)
    tot = freq.sum(1)
    gap = 1.0 - ((M >= 0) * w[:, None]).sum(0) / max(w.sum(), 1e-9)
    freq = (freq + pseudo / 20) / (tot[:, None] + pseudo)
    return freq, gap, tot


def _entropy(freq: np.ndarray) -> np.ndarray:
    return -(freq * np.log(freq + 1e-12)).sum(1) / math.log(20)


def _window(x: np.ndarray, r: int = 4) -> np.ndarray:
    k = np.ones(2 * r + 1) / (2 * r + 1)
    pad = np.pad(x, r, mode="edge")
    return np.convolve(pad, k, mode="valid")


def build_gene_tables(gene: str, ref: str, B: np.ndarray) -> Optional[dict]:
    """Return per-ref-position arrays for one gene (all float, shape [len(ref)+1, 17]; row 0 unused)."""
    fo, fp = RAW / f"{gene}_orthologues.json", RAW / f"{gene}_paralogues.json"
    if not fo.exists():
        return None
    ho = json.loads(fo.read_text())["data"][0]["homologies"]
    ens = "".join(c for c in ho[0]["source"]["align_seq"] if c != "-").upper()
    ens = ens.replace("*", "")
    mp = _map_ref_to_ens(ref, ens)
    L = len(ens)

    def block(homs, keep=None, weight_mode="henikoff"):
        M, deep, pid = _columns(homs, L, keep)
        if len(M) == 0:
            return None
        if weight_mode == "henikoff":
            w = _henikoff(M)
        else:  # closer paralogs count more; weights average to 1
            w = np.maximum(pid, 5.0)
            w = w / w.mean()
        freq, gap, tot = _profile(M, w)
        H = _entropy(freq)
        return dict(M=M, deep=deep, w=w, freq=freq, gap=gap, tot=tot, H=H)

    orth = block(ho)
    deepM = None
    if orth is not None:
        sel = orth["deep"]
        if sel.sum() >= 5:
            M2 = orth["M"][sel]
            f2, g2, t2 = _profile(M2, _henikoff(M2))
            deepM = f2
    par = None
    if fp.exists():
        hp = json.loads(fp.read_text())["data"][0]["homologies"]
        par = block(hp, weight_mode="identity")
    return dict(mp=mp, ens=ens, ref=ref, orth=orth, deep=deepM, par=par, L=L, B=B)


def variant_features(tab: dict, pos: int, wt: str, mt: str) -> np.ndarray:
    out = np.full(len(FEATURE_NAMES), np.nan)
    if tab is None or not (1 <= pos < len(tab["mp"])) or tab["mp"][pos] < 0:
        return out
    j = int(tab["mp"][pos])
    iw, im = _AAI.get(wt, -1), _AAI.get(mt, -1)
    B = tab["B"]

    def fill(prof, off, with_deep=False):
        f = prof["freq"][j]
        out[off + 0] = f[iw] if iw >= 0 else np.nan
        out[off + 1] = f[im] if im >= 0 else np.nan
        out[off + 2] = prof["H"][j]
        out[off + 3] = math.log((f[im] + 0.01) / (f[iw] + 0.01)) if im >= 0 and iw >= 0 else np.nan
        out[off + 4] = float(f @ B[:, im]) if im >= 0 else np.nan
        out[off + 5] = prof["gap"][j]

    if tab["orth"] is not None:
        fill(tab["orth"], 0)
        out[8] = 1 - _window(tab["orth"]["H"])[j]
        out[9] = math.log1p(tab["orth"]["tot"][j])
        if tab["deep"] is not None:
            fd = tab["deep"][j]
            out[6] = fd[iw] if iw >= 0 else np.nan
            out[7] = fd[im] if im >= 0 else np.nan
    if tab["par"] is not None:
        p = tab["par"]
        f = p["freq"][j]
        out[10] = f[iw] if iw >= 0 else np.nan
        out[11] = f[im] if im >= 0 else np.nan
        out[12] = p["H"][j]
        out[13] = math.log((f[im] + 0.01) / (f[iw] + 0.01)) if im >= 0 and iw >= 0 else np.nan
        out[14] = float(f @ B[:, im]) if im >= 0 else np.nan
        out[15] = p["gap"][j]
        out[16] = 1 - _window(p["H"])[j]
    return out


def deep_conservation_features(df, verbose: bool = False) -> np.ndarray:
    """df needs subunit, position, wildtype_aa, variant_aa. Returns [n, 17] with NaN imputed by column median."""
    B = _blosum()
    tabs: dict[str, Optional[dict]] = {}
    X = np.full((len(df), len(FEATURE_NAMES)), np.nan)
    for i, (g, p, w, m) in enumerate(zip(df["subunit"], df["position"], df["wildtype_aa"], df["variant_aa"])):
        g = str(g).upper()
        if g not in tabs:
            from vep_nachr2.data.reference import load_reference_sequence
            try:
                tabs[g] = build_gene_tables(g, load_reference_sequence(g).upper(), B)
            except FileNotFoundError:
                tabs[g] = None
            if verbose:
                print("built", g, flush=True)
        X[i] = variant_features(tabs[g], int(p), str(w).upper(), str(m).upper())
    med = np.nanmedian(X, axis=0)
    bad = np.isnan(X)
    if verbose:
        print("NaN rows per col:", bad.sum(0))
    X[bad] = np.take(med, np.where(bad)[1])
    return X
