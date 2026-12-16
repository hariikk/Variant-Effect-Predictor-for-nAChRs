"""Map residues of any Cys-loop homolog onto human CHRNA7 (reference/precursor numbering) through a STRUCTURE alignment.

structmap_to_a7(uniprot_acc)  -> DataFrame[h_pos, h_wt, a7_pos, a7_wt, dist]
Structure of the homolog: AlphaFold DB model (residues with pLDDT < 60 are dropped before aligning) unless a PDB chain is given.
Target: 7EKT chain A (human alpha7).  Cached in data/processed/structmap/.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd, requests
import biotite.structure as bs, biotite.structure.io.pdbx as pdbx
from Bio import SeqIO
from Bio.Align import PairwiseAligner, substitution_matrices
from vep_nachr2.features.struct_align import structural_align

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/processed/structmap"; CACHE.mkdir(parents=True, exist_ok=True)
T3 = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G','HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V'}
B62 = substitution_matrices.load("BLOSUM62")


def uniprot_seq(acc: str) -> str:
    return requests.get(f"https://rest.uniprot.org/uniprotkb/{acc}.fasta", timeout=60).text.split("\n", 1)[1].replace("\n", "")


def _chain(path, chain, min_plddt=None):
    a = pdbx.get_structure(pdbx.PDBxFile.read(str(path)), model=1, extra_fields=["b_factor"])
    a = a[(a.chain_id == chain) & (a.atom_name == "CA") & (~a.hetero)]
    seen, xyz, seq, resid = set(), [], [], []
    for r in a:
        if r.res_id in seen or r.res_name not in T3: continue
        if min_plddt is not None and r.b_factor < min_plddt: continue
        seen.add(r.res_id); xyz.append(r.coord); seq.append(T3[r.res_name]); resid.append(int(r.res_id))
    return np.array(xyz), "".join(seq), resid


def structmap_to_a7(acc: str, pdb_cif: Path | None = None, chain: str = "A", force: bool = False) -> pd.DataFrame:
    f = CACHE / f"{acc}.csv"
    if f.exists() and not force: return pd.read_csv(f)
    if pdb_cif is None:
        info = requests.get(f"https://alphafold.ebi.ac.uk/api/prediction/{acc}", timeout=60).json()[0]
        pdb_cif = CACHE / f"AF-{acc}.cif"
        if not pdb_cif.exists(): pdb_cif.write_bytes(requests.get(info["cifUrl"], timeout=120).content)
        A, sA, resA = _chain(pdb_cif, "A", min_plddt=60)
    else:
        A, sA, resA = _chain(pdb_cif, chain)
    B, sB, resB = _chain(ROOT / "data/raw/structure_files/7EKT/7EKT.cif", "A")
    ref_a7 = str(next(SeqIO.parse(ROOT / "data/raw/reference_sequences/human/CHRNA7.fasta", "fasta")).seq)
    useq = uniprot_seq(acc)
    pairs, R, t, tm, dist = structural_align(A, sA, B, sB)
    def num(seq, ref):
        al = PairwiseAligner(); al.substitution_matrix = B62; al.open_gap_score, al.extend_gap_score, al.mode = -11, -1, "global"
        a = al.align(seq, ref)[0]; m = {}
        for (s1, e1), (s2, e2) in zip(*a.aligned):
            for k in range(e1 - s1): m[s1 + k] = s2 + k + 1
        return m
    uA, uB = num(sA, useq), num(sB, ref_a7)
    rows = [dict(h_pos=uA[i], h_wt=sA[i], a7_pos=uB[j], a7_wt=sB[j], dist=float(d), tm=tm) for (i, j), d in zip(pairs, dist) if i in uA and j in uB]
    df = pd.DataFrame(rows); df.to_csv(f, index=False); return df
