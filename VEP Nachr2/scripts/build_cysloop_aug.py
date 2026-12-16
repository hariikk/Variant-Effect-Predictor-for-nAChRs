# -*- coding: utf-8 -*-
"""Build training-only Cys-loop homolog rows (GABAA etc.) mapped onto human nAChR positions.

Source 1: GABRB3, Absalom et al. 2022 Nat Commun (PMID 35383156), Supplementary Data 1 "Clinical data"
          (per-variant "Functional consequence": Gain of function / Loss of function / Neutral).
Mapping : global BLOSUM62 alignment of the homolog precursor sequence onto one human nAChR reference
          (the best-scoring of the 16); variants keep the nAChR wild-type residue at the aligned position.
Output  : data/raw/cysloop_aug.csv  (provenance + alignment-quality columns for sensitivity filters)
Run from "VEP Nachr2":  python scripts/build_cysloop_aug.py [path/to/MOESM2.xlsx]
"""
import re, sys
from pathlib import Path
import pandas as pd, requests
from Bio import SeqIO
from Bio.Align import PairwiseAligner, substitution_matrices

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "data/raw/reference_sequences/human"
OUT = ROOT / "data/raw/cysloop_aug.csv"
GENES = ["CHRNA1", "CHRNA2", "CHRNA3", "CHRNA4", "CHRNA5", "CHRNA6", "CHRNA7", "CHRNA9", "CHRNA10",
         "CHRNB1", "CHRNB2", "CHRNB3", "CHRNB4", "CHRND", "CHRNE", "CHRNG"]
THREE = {'Ala': 'A', 'Arg': 'R', 'Asn': 'N', 'Asp': 'D', 'Cys': 'C', 'Gln': 'Q', 'Glu': 'E', 'Gly': 'G', 'His': 'H',
         'Ile': 'I', 'Leu': 'L', 'Lys': 'K', 'Met': 'M', 'Phe': 'F', 'Pro': 'P', 'Ser': 'S', 'Thr': 'T', 'Trp': 'W',
         'Tyr': 'Y', 'Val': 'V'}
EFFECT = {"Gain of function": "GOF", "Loss of function": "LOF", "Neutral": "No net effect"}
B62 = substitution_matrices.load("BLOSUM62")


def uniprot(acc):
    return requests.get(f"https://rest.uniprot.org/uniprotkb/{acc}.fasta", timeout=60).text.split("\n", 1)[1].replace("\n", "")


def gabrb3_variants(xlsx):
    c = pd.read_excel(xlsx, sheet_name=0)
    c.columns = [x.strip() for x in c.columns]
    pc = [x for x in c.columns if x.startswith("p. position")][0]
    fc = [x for x in c.columns if x.startswith("Functional")][0]
    rows = []
    for _, r in c.iterrows():
        m = re.search(r"p\.\(?([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\)?", str(r[pc]))
        if m and m.group(1) in THREE and m.group(3) in THREE and r[fc] in EFFECT:
            rows.append(dict(homolog="GABRB3", wt=THREE[m.group(1)], pos=int(m.group(2)), mt=THREE[m.group(3)],
                             effect=EFFECT[r[fc]], pmid="35383156", doi="10.1038/s41467-022-29280-x",
                             technique="Two-electrode voltage clamp (oocytes)"))
    v = pd.DataFrame(rows).drop_duplicates()
    bad = v.groupby(["wt", "pos", "mt"]).effect.nunique()
    bad = bad[bad > 1].index
    return v[~v.set_index(["wt", "pos", "mt"]).index.isin(bad)].reset_index(drop=True)


def map_to_nachr(v, seq, target=None):
    al = PairwiseAligner()
    al.substitution_matrix = B62
    al.open_gap_score, al.extend_gap_score, al.mode = -11, -1, "global"
    refs = {g: str(next(SeqIO.parse(REF / f"{g}.fasta", "fasta")).seq) for g in GENES}
    best = {g: al.align(seq, t)[0] for g, t in refs.items()}
    target = target or max(best, key=lambda g: best[g].score)
    a, t = best[target], refs[target]
    pm = {}
    for (s1, e1), (s2, e2) in zip(*a.aligned):
        for i in range(e1 - s1):
            pm[s1 + i + 1] = s2 + i + 1
    out = []
    for r in v.itertuples():
        tp = pm.get(r.pos)
        if tp is None:
            continue
        win = [(seq[p - 1], t[pm[p] - 1]) for p in range(r.pos - 5, r.pos + 6) if p in pm and 1 <= p <= len(seq)]
        wid = sum(x == y for x, y in win) / max(len(win), 1)
        twt = t[tp - 1]
        out.append(dict(subunit=target, position=tp, wildtype_aa=twt, variant_aa=r.mt, effect=r.effect,
                        homolog=r.homolog, src_pos=r.pos, src_wt=r.wt, wt_identical=(twt == r.wt),
                        wt_blosum=int(B62[r.wt][twt]), window_identity=round(wid, 2), n_window=len(win),
                        pmid=r.pmid, doi=r.doi, technique=r.technique))
    o = pd.DataFrame(out)
    o = o[o.wildtype_aa != o.variant_aa].copy()
    o["map_quality"] = "weak"
    o.loc[(o.wt_blosum >= 0) & (o.window_identity >= 0.3), "map_quality"] = "core"
    o.loc[o.wt_identical, "map_quality"] = "identical_wt"
    return o, {g: round(x.score) for g, x in best.items()}, target


if __name__ == "__main__":
    xlsx = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\harik\AppData\Local\Temp\gabrb3_dl\MOESM2.xlsx"
    seq = uniprot("P28472")
    v = gabrb3_variants(xlsx)
    assert all(seq[p - 1] == w for w, p in zip(v.wt, v.pos)), "GABRB3 numbering mismatch"
    o, scores, target = map_to_nachr(v, seq)
    o.insert(0, "species", "human")
    o["modification_type"] = "Substitution"; o["pathology"] = "GABRB3 epilepsy"; o["entry_by"] = "cysloop_aug"
    o["n_papers"] = 1; o["n_rows_merged"] = 1; o["is_correct"] = "Yes"; o["original_position"] = o["position"]
    o["mapping_status"] = "cysloop_alignment"
    o.to_csv(OUT, index=False)
    print("target", target, scores)
    print(len(v), "source variants ->", len(o), "mapped rows")
    print(o.map_quality.value_counts().to_dict(), o.effect.value_counts().to_dict())
    print(o.groupby("map_quality").effect.value_counts().unstack(fill_value=0))
