# -*- coding: utf-8 -*-
"""Structure-based GABRB3 -> CHRNA7 residue map (4COF chain A onto 7EKT chain A), in UniProt/reference numbering.
python scripts/gabrb3_structural_map.py"""
import sys, warnings; warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np, pandas as pd, requests
import biotite.structure as bs, biotite.structure.io.pdbx as pdbx
from Bio import SeqIO
from Bio.Align import PairwiseAligner, substitution_matrices
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from vep_nachr2.features.struct_align import structural_align
T3 = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G','HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V'}
B62 = substitution_matrices.load("BLOSUM62")

def chain_ca(path, chain):
    cif = pdbx.PDBxFile.read(str(path))
    a = pdbx.get_structure(cif, model=1)
    a = a[(a.chain_id == chain) & (a.atom_name == "CA") & (~a.hetero)]
    seen, xyz, seq = set(), [], []
    for r in a:
        if r.res_id in seen or r.res_name not in T3: continue
        seen.add(r.res_id); xyz.append(r.coord); seq.append(T3[r.res_name])
    return np.array(xyz), "".join(seq)

def uniprot_numbers(seq, ref):
    al = PairwiseAligner(); al.substitution_matrix = B62; al.open_gap_score, al.extend_gap_score, al.mode = -11, -1, "global"
    a = al.align(seq, ref)[0]; m = {}
    for (s1, e1), (s2, e2) in zip(*a.aligned):
        for k in range(e1 - s1): m[s1 + k] = s2 + k + 1
    return m

ref_b3 = requests.get("https://rest.uniprot.org/uniprotkb/P28472.fasta", timeout=60).text.split("\n", 1)[1].replace("\n", "")
ref_a7 = str(next(SeqIO.parse(ROOT / "data/raw/reference_sequences/human/CHRNA7.fasta", "fasta")).seq)
print("ref lengths", len(ref_b3), len(ref_a7))
TARGETS = [("CHRNA7","7EKT","A"),("CHRNB2","6CNJ","B"),("CHRNB4","6PV7","B"),("CHRNB1","9DMG","E"),("CHRNA4","6CNJ","A")]
ref_b3_chain, _ = chain_ca(ROOT / "data/raw/structure_files/gabrb3/4COF.cif", "A")
A, sA = chain_ca(ROOT / "data/raw/structure_files/gabrb3/4COF.cif", "A")
uA = uniprot_numbers(sA, ref_b3)
(ROOT / "data/processed").mkdir(exist_ok=True)
allrows = []
for gene, pdb, ch in TARGETS:
    ref = str(next(SeqIO.parse(ROOT / f"data/raw/reference_sequences/human/{gene}.fasta", "fasta")).seq)
    B, sB = chain_ca(ROOT / f"data/raw/structure_files/{pdb}/{pdb}.cif", ch)
    pairs, R, t, tm, dist = structural_align(A, sA, B, sB)
    uB = uniprot_numbers(sB, ref)
    rows = [dict(target=gene, gabrb3_pos=uA[i], gabrb3_wt=sA[i], t_pos=uB[j], t_wt=sB[j], dist=float(d)) for (i, j), d in zip(pairs, dist) if i in uA and j in uB]
    df = pd.DataFrame(rows); allrows.append(df)
    print(f"{gene} ({pdb}:{ch}) lenB={len(sB)} aligned={len(df)} TM={tm:.3f} median d={np.median(df.dist):.2f} within4A={np.mean(df.dist<4):.2f} seqid={np.mean(df.gabrb3_wt==df.t_wt):.3f}")
res = pd.concat(allrows); res.to_csv(ROOT / "data/processed/gabrb3_structmap_all.csv", index=False)
print("saved", len(res))
