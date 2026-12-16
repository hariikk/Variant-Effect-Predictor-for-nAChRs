# -*- coding: utf-8 -*-
"""Hand-verified rows from the 2026-12-14 hunt (each row: evidence quoted from the paper full text). Writes VEP Nachr2/data/raw/new_literature/candidates_hunt_20261214.csv
Label rules as in new_literature/README.md (gating/EC50 fold >=3 -> GOF/LOF, 0.67-1.5 -> NNE, grey zone dropped; author-stated CMS class accepted).   python -I -X utf8 data_hunt/hunt_rows_20261214.py"""
import pandas as pd
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / "VEP Nachr2/data/raw/new_literature/candidates_hunt_20261214.csv"
R = []
def add(species, gene, pos, wt, mt, effect, basis, evidence, technique, pmid, doi, year, table="text"):
    R.append(dict(species=species, gene=gene, native_pos=pos, wt=wt, mt=mt, effect=effect, label_basis=basis, fold_keq="", evidence=evidence, technique=technique, pmid=pmid, doi=doi, year=year, source_table=table))
# ---- PMID 38583864  (JBC 2024) human alpha4beta2, single-channel (Bosc23 cells); ratios vs WT
P, D, Y = "38583864", "10.1016/j.jbc.2024.107266", 2024
T = "Single-channel recording (Bosc 23 cells, human alpha4beta2)"
add("Human", "CHRNA4", 261, "T", "L", "GOF", "reported_numbers(mean open time 10.9x WT, burst 21.4x)", "Table 'Effect of alpha4 variants on mean channel open time': alpha4 Thr261Leu (alpha4)2(beta2)3 10.9 (10.5-11.5), p<0.0001; mean burst duration 21.4 (19.9-22.7)", T, P, D, Y, "Table open time / burst")
add("Human", "CHRNA4", 261, "T", "I", "GOF", "reported_numbers(mean open time 9.94x WT, burst 16.0x)", "alpha4 Thr261Ile 9.94 (9.58-10.31), p<0.0001; burst 16.0 (15.1-16.9)", T, P, D, Y, "Table open time / burst")
add("Human", "CHRNA4", 261, "T", "V", "GOF", "reported_numbers(mean open time 5.41x WT, burst 6.97x)", "alpha4 Thr261Val 5.41 (5.27-5.56), p=0.0010; burst 6.97 (6.74-7.20)", T, P, D, Y, "Table open time / burst")
add("Human", "CHRNA4", 261, "T", "A", "No net effect", "reported_numbers(mean open time 1.08x WT, burst 1.26x, p~1)", "alpha4 Thr261Ala 1.08 (1.02-1.13), p=0.9774; burst 1.26, p=0.9963", T, P, D, Y, "Table open time / burst")
add("Human", "CHRNB2", 215, "N", "V", "No net effect", "reported_numbers(mean open time 0.858x WT, burst 1.08x, p>0.8)", "beta2 Asn215Val (alpha4)2(beta2Asn215Val)3 0.858 (0.816-0.899), p=0.8471; burst 1.08, p=0.9029", T, P, D, Y, "Table open time / burst")
# ---- PMID 39120784  (CMLS 2024) rat alpha9alpha10, TEVC oocytes; EC50 WT alpha9alpha10 = 17 +- 4 uM
P, D, Y = "39120784", "10.1007/s00018-024-05381-2", 2024
T = "TEVC (Xenopus oocytes), rat alpha9alpha10"
add("Rat", "CHRNA9", 72, "E", "Q", "LOF", "author_stated(mutant receptors failed to respond to 1 mM ACh)", "alpha9E72Qalpha10 and alpha9E202Qalpha10 mutant receptors failed to respond to 1 mM ACh", T, P, D, Y)
add("Rat", "CHRNA9", 202, "E", "Q", "LOF", "author_stated(mutant receptors failed to respond to 1 mM ACh)", "alpha9E72Qalpha10 and alpha9E202Qalpha10 mutant receptors failed to respond to 1 mM ACh", T, P, D, Y)
add("Rat", "CHRNA10", 71, "E", "Q", "LOF", "reported_numbers(EC50 104 +- 20 vs WT 17 +- 4 uM = 6.1x, p=0.0286)", "Table 1: alpha9alpha10E71Q EC50 104 +- 20 uM (p 0.0286*); WT alpha9alpha10 17 +- 4 uM", T, P, D, Y, "Table 1")
add("Rat", "CHRNA10", 201, "E", "Q", "LOF", "reported_numbers(EC50 135 +- 23 vs WT 17 +- 4 uM = 7.9x, p=0.0159)", "Table 1: alpha9alpha10E201Q EC50 135 +- 23 uM (p 0.0159*)", T, P, D, Y, "Table 1")
add("Rat", "CHRNA10", 287, "E", "Q", "No net effect", "reported_numbers(EC50 20 +- 4 vs WT 17 +- 4 uM = 1.2x, p=0.53)", "Table 1: alpha9alpha10E287Q EC50 20 +- 4 uM (p 0.5333)", T, P, D, Y, "Table 1")
# ---- PMID 24177919  (Pflugers Arch 2014) rat alpha7, oocytes + GCaMP3 (rat numbering; D42/D44/K46 = human D40/D42/K44)
P, D, Y = "24177919", "10.1007/s00424-013-1385-y", 2014
T = "TEVC + calcium imaging, rat alpha7"
add("Rat", "CHRNA7", 44, "D", "A", "LOF", "author_stated(current amplitude -467 vs -1321 pA WT; calcium permeability lost in 87% of cells; mean open time 0.81 vs 0.32 ms)", "The current amplitude of the D44A mutant was significantly decreased (-467+-34 vs -1,321+-113 pA for WT); this residue is crucial for both gating and the calcium permeability of the alpha7 nAChR", T, P, D, Y)
add("Rat", "CHRNA7", 42, "D", "A", "No net effect", "reported_numbers(amplitude not different; EC50 142 vs WT 109 uM = 1.3x; Ca permeability unchanged)", "there was no significant difference in amplitude for either the D42A or K46A mutants; EC50 D42A 142 uM vs WT 109 uM", T, P, D, Y)
add("Rat", "CHRNA7", 46, "K", "A", "No net effect", "reported_numbers(amplitude not different; EC50 145 vs WT 109 uM = 1.3x; Ca permeability unchanged)", "there was no significant difference in amplitude for either the D42A or K46A mutants; EC50 K46A 145 uM vs WT 109 uM", T, P, D, Y)
# ---- PMID 42386970  (Nature 2026) human adult muscle AChR, HEK293, single-channel / whole-cell; CMS class stated by authors
P, D, Y = "42386970", "10.1038/s41586-026-10706-1", 2026
T = "Single-channel and whole-cell recording (HEK293S, human adult muscle AChR)"
for g, pos, wt, mt, e, q in [("CHRNE", 121, "P", "L", "LOF", "fast-channel CMS mutation: reduced ACh binding affinity and channel gating (epsilonP121L)"), ("CHRNE", 175, "D", "N", "LOF", "fast-channel CMS mutation at the complementary face of the ACh binding site (epsilonD175N)"),
                             ("CHRNE", 55, "W", "R", "LOF", "fast-channel CMS mutation at the complementary face of the ACh binding site (epsilonW55R)"), ("CHRNA1", 132, "V", "L", "LOF", "fast-channel CMS mutation in the Cys-loop that couples binding to gating (alphaV132L; patients unable to hold head upright)"),
                             ("CHRNA1", 188, "V", "M", "LOF", "fast-channel CMS mutation at the principal face of the ACh binding site (alphaV188M; severely reduced agonist affinity and gating efficiency)"), ("CHRNA1", 285, "V", "I", "LOF", "fast-channel CMS mutation on the TMD M3 helix (alphaV285I)"),
                             ("CHRNE", 269, "L", "F", "GOF", "slow-channel CMS mutation (epsilonL269F) producing an abnormally widened pore"), ("CHRNB1", 266, "V", "M", "GOF", "slow-channel CMS mutation (betaV266M) disrupts the 13' valine ring, channel openings in the absence of ACh"),
                             ("CHRNA1", 249, "V", "F", "GOF", "slow-channel CMS mutation (alphaV249F) widened pore"), ("CHRNE", 264, "T", "P", "GOF", "slow-channel CMS mutation (epsilonT264P)")]:
    add("Human", g, pos, wt, mt, e, "author_stated(" + q + ")", q, T, P, D, Y)
# ---- PMID 27649498 (PLoS One 2016) human muscle alpha1beta1deltaepsilon, ion-flux assay: third single mutant studied (Y233H, V275M already in the table)
add("Human", "CHRNA1", 233, "Y", "N", "GOF", "author_stated(three single point mutations Y233N, Y233H, V275M enhance the potencies of five channel agonists = gain-of-function)", "Three single point mutations (Y233N, Y233H, and V275M) were studied further, and found to enhance the potencies of five channel agonists tested ... a gain-of-function phenotype", "Ion flux (membrane-potential dye), HEK293, human muscle alpha1beta1deltaepsilon", "27649498", "10.1371/journal.pone.0163129", 2016)
# ---- PMID 28797116 (PLoS One 2017) ACh EC50 tables (calcium imaging; electrophysiology confirms)
T = "Calcium imaging (Case12) + whole-cell patch clamp"
add("Human", "CHRNA7", 187, "F", "S", "LOF", "reported_numbers(ACh EC50 40.85 vs WT 8.69 uM = 4.7x; epibatidine 111 vs 15.4 nM = 7.2x)", "Table: human alpha7 nAChR [F187S] ACh EC50 40.85 (15.04-110.95) uM; human alpha7 WT 8.69 (4.79-15.8) uM. The strongest decrease in the affinity was observed for mutations at positions 187 and 119", T, "28797116", "10.1371/journal.pone.0181936", 2017, "Table 2")
add("Rat", "CHRNA7", 119, "L", "D", "LOF", "reported_numbers(ACh EC50 43.4 vs 6.5 uM = 6.6x by calcium imaging; 2126 vs 193 uM = 11x by electrophysiology)", "Table: rat alpha7 [L119D] ACh EC50 43.36 uM vs WT 6.54 uM (calcium imaging); 2125.9 vs 192.7 uM (electrophysiology). Adjudicates the NNE-vs-LOF conflict: the NNE label came from a toxin paper", T, "28797116", "10.1371/journal.pone.0181936", 2017, "Tables 2 and 3")
# ---- PMID 29497086 (Sci Rep 2018) human muscle alpha1 F227 substitution series on the WT background (text of Results; details in Table S3)
T = "TEVC (Xenopus oocytes), human muscle alpha1beta1deltaepsilon"
_q = "Substitutions of Phe227 by aliphatic (Val, Leu), aromatic (Tyr, Trp), and charged (Lys, Glu) residues (Table S3) had little effect on WT-nAChR, although no ACh-induced current was observed for F227L"
for _mt in "VYWKE":
    add("Human", "CHRNA1", 227, "F", _mt, "No net effect", "author_stated(had little effect on WT-nAChR; Table S3)", _q, T, "29497086", "10.1038/s41598-018-22150-x", 2018, "text / Table S3")
add("Human", "CHRNA1", 227, "F", "L", "LOF", "author_stated(no ACh-induced current was observed for F227L)", _q, T, "29497086", "10.1038/s41598-018-22150-x", 2018, "text / Table S3")
# rows found after the plus4 feature matrix was frozen go to the NEXT build: they are written to pending_hunt_*.csv (rename to candidates_hunt_*.csv when building plus5)
R_FIRST = len(R)
# ---- PMID 29367459 (JBC 2018) human epsilon subunit, single-channel: single mutants that gave NO detectable single-channel current
_q = "neither epsilonD138R, epsilonR218D nor epsilonD138R/epsilonR218D yielded detectable single-channel currents, suggesting these residues are structurally crucial"
add("Human", "CHRNE", 138, "D", "R", "LOF", "author_stated(no detectable single-channel currents)", _q, "Single-channel recording (HEK293, human adult AChR)", "29367459", "10.1172/jci.insight.97826", 2018, "text")
add("Human", "CHRNE", 218, "R", "D", "LOF", "author_stated(no detectable single-channel currents)", _q, "Single-channel recording (HEK293, human adult AChR)", "29367459", "10.1172/jci.insight.97826", 2018, "text")
PEND = OUT.with_name("pending_hunt_20261214b.csv")
pd.DataFrame(R[:R_FIRST]).to_csv(OUT, index=False); pd.DataFrame(R[R_FIRST:]).to_csv(PEND, index=False); print(R_FIRST, "rows ->", OUT.name, "|", len(R) - R_FIRST, "rows ->", PEND.name)
