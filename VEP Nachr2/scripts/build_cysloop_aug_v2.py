# -*- coding: utf-8 -*-
"""Cys-loop homolog rows mapped onto CHRNA7 with a STRUCTURE-based alignment (TM-align-style, 4COF chain A -> 7EKT chain A).
Verified source: Absalom et al. 2022 Nat Commun (PMID 35383156) Supplementary Data 1 (MOESM2); 53 unique missense, labels
re-derived from the paper's EC50 source data (50/51 agree) and counts match the text (20 GOF / 24 LOF incl. 1 insertion / 10 neutral).
Output: data/raw/cysloop_aug_v2.csv (same schema as v1) -- TRAINING-ONLY rows, never a test row.
python scripts/build_cysloop_aug_v2.py"""
import re, sys
from pathlib import Path
import pandas as pd
from Bio.Align import substitution_matrices
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
B62 = substitution_matrices.load("BLOSUM62")
T = {'Ala':'A','Arg':'R','Asn':'N','Asp':'D','Cys':'C','Gln':'Q','Glu':'E','Gly':'G','His':'H','Ile':'I','Leu':'L','Lys':'K','Met':'M','Phe':'F','Pro':'P','Ser':'S','Thr':'T','Trp':'W','Tyr':'Y','Val':'V'}
EFF = {"Gain of function": "GOF", "Loss of function": "LOF", "Neutral": "No net effect"}
c = pd.read_excel(ROOT / "data/raw/absalom2022_MOESM2_clinical.xlsx"); c.columns = [x.strip() for x in c.columns]
var = {}
for p, f in zip(c["p. position"], c["Functional consequence"]):
    m = re.search(r"p\.\(?([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\)?", str(p))
    if m and f in EFF: var[(T[m[1]], int(m[2]), T[m[3]])] = EFF[f]
sm = pd.read_csv(ROOT / "data/processed/gabrb3_structmap_all.csv"); sm = sm[sm.target == "CHRNA7"].set_index("gabrb3_pos")
rows = []
for (w, p, mt), eff in sorted(var.items(), key=lambda x: x[0][1]):
    if p not in sm.index: continue
    r = sm.loc[p]; assert r.gabrb3_wt == w
    if r.t_wt == mt: continue
    q = "weak"
    if r.dist < 2.5 and B62[w][r.t_wt] >= 0: q = "core"
    if r.t_wt == w and r.dist < 2.5: q = "identical_wt"
    rows.append(dict(species="human", subunit="CHRNA7", position=int(r.t_pos), wildtype_aa=r.t_wt, variant_aa=mt, effect=eff, homolog="GABRB3",
                     src_pos=p, src_wt=w, wt_identical=bool(r.t_wt == w), wt_blosum=int(B62[w][r.t_wt]), struct_dist=round(float(r.dist), 2),
                     pmid="35383156", doi="10.1038/s41467-022-29280-x", technique="Two-electrode voltage clamp (oocytes)", map_quality=q,
                     modification_type="Substitution", pathology="GABRB3 epilepsy", entry_by="cysloop_aug_v2", n_papers=1, n_rows_merged=1,
                     is_correct="Yes", original_position=int(r.t_pos), mapping_status="cysloop_structalign"))
o = pd.DataFrame(rows)
dup = o.duplicated(["position", "variant_aa"], keep=False)
print("rows", len(o), "| duplicate (pos,mt):", int(dup.sum())); print(o[dup][["src_wt","src_pos","position","wildtype_aa","variant_aa","effect"]])
conf = o.groupby(["position","variant_aa"]).effect.nunique(); conf = conf[conf > 1].index
o = o[~o.set_index(["position", "variant_aa"]).index.isin(conf)].drop_duplicates(["position", "variant_aa", "effect"])
print(o.map_quality.value_counts().to_dict()); print(pd.crosstab(o.map_quality, o.effect))
o.to_csv(ROOT / "data/raw/cysloop_aug_v2.csv", index=False); print("saved", len(o))
