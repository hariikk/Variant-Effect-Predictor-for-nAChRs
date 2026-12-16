# -*- coding: utf-8 -*-
"""Hand-read rows (abstract/full-text statements by the authors).  Every row carries the verbatim evidence and a label_basis.
Output: data/raw/new_literature/manual_rows.csv     python scripts/curate_manual_rows.py"""
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent

import json, requests
_DC = ROOT / "data/raw/new_literature/doi_cache.json"
_dc = json.loads(_DC.read_text()) if _DC.exists() else {}
def doi_of(pmid):
    if pmid not in _dc:
        r = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi", params={"db": "pubmed", "id": pmid, "retmode": "json"}, timeout=60).json()["result"][pmid]
        _dc[pmid] = next((x["value"] for x in r["articleids"] if x["idtype"] == "doi"), ""); _DC.write_text(json.dumps(_dc))
    return _dc[pmid]
R = []
def add(species, gene, pos, wt, mt, effect, basis, evidence, tech, pmid, doi, year):
    R.append(dict(species=species, gene=gene, native_pos=pos, wt=wt, mt=mt, effect=effect, label_basis=basis, fold_keq=None, evidence=evidence, technique=tech, pmid=pmid, doi=doi, year=year, source_table="text"))
# --- Kudryavtsev 2021, Molecules (mouse muscle nAChR in HEK293T; Ca2+ imaging + patch clamp)
D1 = "10.3390/molecules26051278"
add("Mouse", "CHRNA1", 153, "G", "S", "GOF", "author_stated(slow-channel mutant; EC50 146 vs 2503 nM, larger amplitude p<0.05)", "G153S EC50 146 nM vs WT 2503 nM; mean ACh-evoked current amplitude higher than WT (p<0.05)", "Fluorescent Ca2+ imaging; patch clamp", "33652901", D1, 2021)
add("Mouse", "CHRNA1", 199, "L", "T", "No net effect", "reported_numbers(EC50 2607 vs WT 2503 nM; decay tau 14.2 vs 15.0 s)", "solo L199T has EC50 almost identical to that of WT; Table 1: WT 2503 nM / tau 15.0 s; L199T 2607 nM / tau 14.2 s", "Fluorescent Ca2+ imaging", "33652901", D1, 2021)
# --- Wang, Auerbach, ..., Sine 1997 JGP (mouse AChR in 293 HEK cells; single-channel)
D2 = "10.1085/jgp.109.6.757"
add("Mouse", "CHRNA1", 217, "N", "K", "GOF", "author_stated(slow-channel CMS mutation; ACh dissociation 10-20x slower; affinity enhanced ~20x)", "alphaN217K: ACh dissociates 10- to 20-fold more slowly, >10 openings per activation; apparent ACh affinity enhanced 20-fold", "Single-channel recording", "9222901", D2, 1997)
add("Mouse", "CHRNA1", 217, "N", "Q", "No net effect", "author_stated(activation rate constants virtually indistinguishable from WT)", "alphaN217Q: virtually indistinguishable activation rate constants from wild type; 'little or no change in activation properties'", "Single-channel recording", "9222901", D2, 1997)
add("Mouse", "CHRNA1", 217, "N", "E", "No net effect", "author_stated(activation rate constants similar to WT)", "alphaN217E: activation rate constants similar to wild type; 'little or no change in activation properties'", "Single-channel recording", "9222901", D2, 1997)
for g in ("CHRNB1", "CHRND", "CHRNE"):
    add("Mouse", g, 217, "N", "K", "No net effect", "author_stated(lysine at the equivalent residue of beta/epsilon/delta does not affect kinetics or affinity)", "Substituting lysine for the equivalent asparagine in the beta, epsilon, or delta subunits does not affect the kinetics of receptor activation or apparent agonist affinity", "Single-channel recording", "9222901", D2, 1997)
# --- Ohno-lab-style abstract statement: mouse alpha D200 (J Physiol 1996)
D3 = "10.1113/jphysiol.1996.sp021676"
add("Mouse", "CHRNA1", 200, "D", "N", "LOF", "author_stated(gating equilibrium constant decreased up to 1200-fold)", "alpha D200N slows channel opening 100-fold (adult AChR), closing 3-fold faster; gating equilibrium constant decreased up to 1200-fold", "Single-channel recording", "8910207", D3, 1996)
for mt in "EKQ":
    add("Mouse", "CHRNA1", 200, "D", mt, "LOF", "author_stated(gating similarly impaired)", f"Gating is similarly impaired with the substitutions of E, K and Q at position alpha 200 (alpha D200{mt})", "Single-channel recording", "8910207", D3, 1996)
# --- human epsilonL78P slow-channel CMS (J Physiol 2005)
add("Human", "CHRNE", 78, "L", "P", "GOF", "author_stated(slow-channel CMS mutation; prolonged activations; decreased ACh dissociation)", "epsilonL78P: prolonged activations (long bursts); main reason a decrease in ACh dissociation rate from diliganded receptors; known to cause slow-channel myasthenic syndrome", "Single-channel recording", "15731194", "10.1113/jphysiol.2004.081497", 2005)
# --- mouse alpha1 F189S/P194S (BJP 2007): agonist EC50 not substantially altered
D4 = "10.1038/sj.bjp.0707156"
for wt, p, mt in (("F", 189, "S"), ("P", 194, "S")):
    add("Mouse", "CHRNA1", p, wt, mt, "No net effect", "author_stated(ACh EC50 not substantially altered)", f"alpha1:{wt}{p}{mt}: acetylcholine EC50 values of muscle AChRs were not substantially altered by the non-conservative mutation", "TEVC (oocytes)", "17293883", D4, 2007)

# --- Auerbach & Akk 1998 JGP: mouse adult AChR in HEK293; Table II gating equilibrium constant theta (WT adult 45.0). ratio=theta_mut/theta_wt
D5 = "10.1085/jgp.112.2.181"
for g, p, wt, mt, th in (("CHRNA1", 149, "W", "F", 0.7), ("CHRNA1", 93, "Y", "F", 0.7), ("CHRNA1", 93, "Y", "W", 0.4), ("CHRNA1", 198, "Y", "F", 10.0), ("CHRNE", 175, "D", "N", 0.6), ("CHRNE", 184, "E", "I", 0.8)):
    r = th / 45.0
    add("Mouse", g, p, wt, mt, "LOF", "gating_equilibrium_constant_ratio(<=1/3 LOF)", f"Table II: theta WT adult 45.0; {g[-1] if g!='CHRNA1' else 'alpha'} {wt}{p}{mt} theta {th} (ratio {r:.3f}); theta = gating equilibrium constant beta/alpha", "Single-channel recording (HEK293)", "9689026", D5, 1998)
# --- Elenes et al 2006 JGP: mouse muscle AChR in HEK293; deltaS268 (M2 12') series; tau deactivation WT/epsilon 0.99 ms. ratio>=3 -> prolonged (gain-of-function mutant series)
D6 = "10.1085/jgp.200609570"
for mt, tau in (("T", 7.5), ("C", 8.0), ("E", 12.4), ("D", 15.4), ("H", 16.0), ("V", 18.7), ("N", 24.0), ("Q", 28.0)):
    add("Mouse", "CHRND", 268, "S", mt, "GOF", "deactivation_tau_ratio(>=3 -> prolonged currents, gain-of-function series per title/Table 1)", f"Table 1: tau deactivation WT 0.99 ms; deltaS268{mt} {tau} ms (x{tau/0.99:.1f})", "Single-channel/patch recording (HEK293)", "17074980", D6, 2006)
for mt, tau in (("A", 0.72), ("G", 1.4)):
    add("Mouse", "CHRND", 268, "S", mt, "No net effect", "deactivation_tau_ratio(0.67-1.5)", f"Table 1: tau deactivation WT 0.99 ms; deltaS268{mt} {tau} ms (x{tau/0.99:.2f}) - not prolonged", "Single-channel/patch recording (HEK293)", "17074980", D6, 2006)

# --- Bouzat/Auerbach-lab alphaT422 (M4) series, JGP 2000 (PMID 10779322); mouse AChR in HEK293; Table T2 theta2 (WT 35)
D7 = "10.1085/jgp.115.5.663"
for mt, th in (("V", 3.2), ("A", 1.2), ("W", 1.2), ("Y", 0.7), ("C", 1.2)):
    add("Mouse", "CHRNA1", 422, "T", mt, "LOF", "gating_equilibrium_constant_ratio(<=1/3 LOF)", f"Table T2: theta2 WT 35; alphaT422{mt} theta2 {th} (ratio {th/35:.3f}); abstract: aromatic/nonpolar mutations slow opening 2-7x and speed closing 4-9x", "Single-channel recording (HEK293)", "10779322", D7, 2000)
for mt in "SN":
    add("Mouse", "CHRNA1", 422, "T", mt, "No net effect", "author_stated(serine and asparagine mutations largely preserve the kinetics of the wild-type receptor)", f"abstract: serine and asparagine mutations of alphaT422 largely preserve the kinetics of the wild-type receptor (alphaT422{mt})", "Single-channel recording (HEK293)", "10779322", D7, 2000)
# --- M2 12' residues, JGP 2000 (PMID 10779320); Table T2 theta2 in 20 mM choline (WT 0.054)
D8 = "10.1085/jgp.115.5.637"
for g, p_, wt, mt, th, lab in (("CHRNA1", 254, "T", "S", 0.043, "No net effect"), ("CHRNB1", 265, "T", "S", 0.265, "GOF"), ("CHRNE", 264, "T", "S", 0.189, "GOF"), ("CHRND", 268, "S", "T", 0.783, "GOF")):
    add("Mouse", g, p_, wt, mt, lab, "gating_equilibrium_constant_ratio(>=3 GOF; 0.67-1.5 NNE)", f"Table T2 (20 mM choline): theta2 WT 0.054; {wt}{p_}{mt} theta2 {th} (ratio {th/0.054:.2f})", "Single-channel recording (HEK293)", "10779320", D8, 2000)

# ===== abstract-explicit rows from papers the project had flagged as inaccessible (paywalled); evidence = authors' own abstract statements =====
def A(pmid, species, g, pos, wt, mt, eff, basis, ev, tech, year):
    add(species, g, pos, wt, mt, eff, basis, ev, tech, pmid, doi_of(pmid), year)
T = "TEVC (Xenopus oocytes)"
A("15742216", "Human", "CHRNB4", 136, "R", "W", "GOF", "author_stated(higher ACh sensitivity, lower EC50 than wild type)", "alpha4beta4 in oocytes: R136W had a higher sensitivity to acetylcholine and lower EC50 than the wild-type", T, 2005)
A("15742216", "Human", "CHRNB4", 467, "M", "V", "GOF", "author_stated(higher ACh sensitivity, lower EC50 than wild type)", "alpha4beta4 in oocytes: M467V had a higher sensitivity to acetylcholine and lower EC50 than the wild-type", T, 2005)
A("15742216", "Human", "CHRNB4", 91, "T", "I", "LOF", "author_stated(lower ACh sensitivity, larger EC50)", "alpha4beta4 in oocytes: T91I had lower sensitivity to acetylcholine and the EC50 was larger than in wild-type", T, 2005)
A("15742216", "Human", "CHRNB4", 140, "S", "G", "No net effect", "author_stated(dose-response similar to wild type)", "alpha4beta4 in oocytes: S140G dose-response relationship similar to the wild-type", T, 2005)
A("15964197", "Human", "CHRNB2", 312, "I", "M", "GOF", "author_stated(markedly increased ACh sensitivity)", "CHRNB2 I312M markedly increases the receptor's sensitivity to acetylcholine (ADNFLE, de novo)", "Electrophysiology (heterologous expression)", 2005)
for mt_, pos_, wt_ in (("M", 156, "V"), ("I", 254, "T"), ("I", 269, "S")):
    A("9158151", "Human", "CHRNA1", pos_, wt_, mt_, "GOF", "author_stated(slow-channel CMS mutation; prolongs channel activation episodes)", f"single-channel recordings of human AChR in oocytes: alpha {wt_}{pos_}{mt_} (SCCMS) prolongs channel activation episodes", "Single-channel recording (oocytes)", 1997)
A("8872460", "Human", "CHRNE", 269, "L", "F", "GOF", "author_stated(slow-channel CMS; slows closure, raises apparent affinity, leaky openings)", "epsilon L269F slows channel closure, increases apparent ACh affinity, enhances desensitization, pathologic openings without ACh", "Single-channel recording (HEK cells)", 1996)
A("8872460", "Human", "CHRNB1", 266, "V", "M", "GOF", "author_stated(slow-channel CMS; slows closure, raises apparent affinity, leaky openings)", "beta V266M slows the rate of channel closure, increases apparent affinity for ACh and causes pathologic openings in the absence of ACh", "Single-channel recording (HEK cells)", 1996)
A("8872460", "Human", "CHRNA1", 217, "N", "K", "GOF", "author_stated(slow-channel CMS; slows closure, raises apparent affinity)", "alpha N217K slows the rate of channel closure, increases apparent ACh affinity and enhances desensitization", "Single-channel recording (HEK cells)", 1996)
A("8872460", "Human", "CHRND", 267, "Q", "E", "No net effect", "author_stated(delta Q267E has none of these effects: rare polymorphism or benign)", "delta Q267E has none of these effects (no slowed closure, no affinity change, no leak) and is therefore a rare polymorphism or a benign mutation", "Single-channel recording (HEK cells)", 1996)
for pos_, wt_, mt_ in ((78, "L", "P"), (221, "L", "F")):
    A("12141316", "Human", "CHRNE", pos_, wt_, mt_, "GOF", "author_stated(slow-channel CMS; prolongs ACh-induced channel activations)", f"epsilon {wt_}{pos_}{mt_}: both mutations prolonged ACh-induced ion channel activations (single-channel, HEK293)", "Single-channel recording (HEK293)", 2002)
A("12499478", "Human", "CHRND", 250, "P", "Q", "LOF", "author_stated(fast-channel: hinders opening, speeds ACh dissociation, hinders assembly)", "delta P250Q hinders delta/alpha association, hinders opening of the doubly occupied receptor and speeds ACh dissociation (fast-channel CMS)", "Single-channel recording (HEK cells)", 2002)
A("12499478", "Human", "CHRND", 250, "P", "L", "LOF", "author_stated(mutagenesis: deltaP250L also has fast-channel effects)", "mutagenesis studies indicate that delta P250L also has fast-channel effects", "Single-channel recording (HEK cells)", 2002)
for mt_ in "TSY":
    hl = {"T": 930, "S": 700, "Y": 650}[mt_]
    A("20837638", "Rat", "CHRNA7", 180, "P", mt_, "GOF", "desensitization_half_time_ratio(>=3: slowed desensitization dramatically; WT 90 ms)", f"alpha7-P180{mt_}: half-time of desensitization ~{hl} ms vs 90 ms wild type (x{hl/90:.1f}); single-channel: reduced closed time for P180T", "TEVC (Xenopus oocytes)", 2010)
A("16826524", "Human", "CHRNA2", 279, "I", "N", "GOF", "author_stated(markedly increases receptor sensitivity to ACh)", "I279N in the first transmembrane domain markedly increases the receptor sensitivity to acetylcholine (whole-cell, HEK293)", "Whole-cell patch clamp (HEK293)", 2006)
A("11104662", "Human", "CHRNB2", 287, "V", "M", "GOF", "author_stated(~10-fold increase in ACh sensitivity)", "V287M in M2: functional receptors highly expressed in oocytes, approximately 10-fold increase in acetylcholine sensitivity", T, 2000)
A("10195214", "Human", "CHRNA1", 285, "V", "I", "LOF", "author_stated(CMS; slow opening, rapid closing, attenuated endplate currents)", "alpha V285I in M3: abnormally slow opening and rapid closing rates; attenuates endplate currents, abnormally brief single-channel currents", "Single-channel recording (HEK cells)", 1999)
A("22592360", "Human", "CHRNE", 55, "W", "R", "LOF", "author_stated(30-fold lower apparent affinity, 75-fold lower gating efficiency)", "epsilon W55R at the alpha/epsilon agonist site: 30-fold reduced apparent agonist affinity, 75-fold reduced gating efficiency, strikingly attenuated Popen", "Patch clamp (HEK cells)", 2012)
A("41966377", "Human", "CHRNA9", 147, "T", "A", "LOF", "author_stated(ACh potency reduced 6-fold in alpha9alpha10, 21-fold in alpha9)", "T147A reduces ACh potency 6-fold in alpha9alpha10 heteromeric receptors and 21-fold in alpha9 homomeric receptors", T, 2026)

# --- PNAS 2026 (PMID 42228531): two fast-channel CMS mutants used as references (patch clamp, human adult AChR)
A("42228531", "Human", "CHRNE", 141, "P", "L", "LOF", "author_stated(known fast-channel CMS mutation: reduced channel open time)", "DC-98 tested on two known fast-channel mutant AChR (epsilon Pro141Leu and beta Ile308Ser) observed in fast-channel myasthenic syndrome patients; epsilonP141L = fast-channel (reduced burst duration)", "Single-channel recording", 2026)
A("42228531", "Human", "CHRNB1", 308, "I", "S", "LOF", "author_stated(known fast-channel CMS mutation: reduced channel open time)", "beta Ile308Ser: known fast-channel mutant AChR from fast-channel myasthenic syndrome patients", "Single-channel recording", 2026)
# --- Human alpha1 random mutagenesis screen (PLoS One 2016, PMID 27649498): single point mutants characterised further; fold-increase in agonist potency (EC50 WT/mutant) in 5 agonists
A("27649498", "Human", "CHRNA1", 233, "Y", "H", "GOF", "ec50_ratio(<=1/3 in all five agonists: fold increase 3.7-17; authors: gain-of-function phenotype)", "alpha1-Y233H enhances potency of five agonists: epibatidine 10x, anatoxin 17x, DMPP 10x, cytisine 3.7x, nicotine 2.6x (Table 5; WT EC50 epibatidine 72 nM vs 7 nM)", "Ion flux (membrane-potential dye), HEK293, human muscle alpha1beta1deltaepsilon", 2016)
A("27649498", "Human", "CHRNA1", 275, "V", "M", "GOF", "ec50_ratio(<=1/3 in all five agonists except nicotine 7.5x: fold increase 4.1-33; authors: gain-of-function phenotype)", "alpha1-V275M enhances potency of five agonists: epibatidine 17x, anatoxin 33x, DMPP 25x, cytisine 4.1x, nicotine 7.5x (Table 5)", "Ion flux (membrane-potential dye), HEK293, human muscle alpha1beta1deltaepsilon", 2016)
# --- rescued from PMC HTML (efetch XML had no body): Cys-loop Asp / pre-M1 Arg of the human adult AChR (J Biol Chem 2016, PMID 26698174; single-channel kinetics, BOSC 23, mature numbering verified by wt residue)
T = "Single-channel kinetic analysis (patch clamp), human adult AChR in BOSC 23 cells"
A("26698174", "Human", "CHRNA1", 138, "D", "N", "LOF", "theta_ratio(<=1/3: gating equilibrium 0.28 vs WT 24)", "alphaD138N: theta 0.28 +- 0.0048 vs WT 24 +- 0.44 (Table: beta 2,200 s-1, alpha 8,000 s-1; dG 2.61 kcal/mol)", T, 2016)
A("26698174", "Human", "CHRNB1", 138, "D", "N", "LOF", "theta_ratio(<=1/3: gating equilibrium 4.7 vs WT 24)", "betaD138N: theta 4.7 +- 0.073 vs WT 24 +- 0.44 (ratio 0.20)", T, 2016)
A("26698174", "Human", "CHRND", 140, "D", "N", "No net effect", "theta_ratio(0.67-1.5: gating equilibrium 18 vs WT 24 = 0.75)", "deltaD140N: theta 18 +- 0.22 vs WT 24 +- 0.44 (ratio 0.75; dG 0.17 kcal/mol)", T, 2016)
A("26698174", "Human", "CHRNA1", 138, "D", "E", "No net effect", "theta_ratio(0.67-1.5: gating equilibrium 18 vs WT 24 = 0.75)", "alphaD138E: theta 18 +- 0.31 vs WT 24 +- 0.44 (ratio 0.75; dG 0.17 kcal/mol)", T, 2016)
# --- rat alpha7 proline 180 (PMC3008848 Table 1, PMID 20837638): desensitization half-time ratios vs WT 90.2 ms
for mt_, hl in (("D", 357), ("V", 524)):
    A("20837638", "Rat", "CHRNA7", 180, "P", mt_, "GOF", f"desensitization_half_time_ratio(>=3: WT 90.2 ms)", f"alpha7-P180{mt_}: desensitization half-time {hl} ms vs WT 90.2 ms ({hl/90.2:.1f}x slower; Table 1, amplitude also larger)", "TEVC (oocytes), rat alpha7", 2010)
pd.DataFrame(R).to_csv(ROOT / "data/raw/new_literature/manual_rows.csv", index=False); print(len(R))
