"""Append every paper touched in the 2026-12-14 hunt to data_hunt/hunt_log.csv (then run build_ledger.py).  python -I -X utf8 data_hunt/update_hunt_log.py"""
import pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; D = "2026-12-14"
rows = []
c = pd.read_csv(HERE / "candidates_pubmed.csv", dtype=str).fillna("")
scan = pd.read_csv(HERE / "scan_results.csv", dtype=str).fillna(""); scanned = dict(zip(scan.pmcid, scan.n_valid))
for r in c.itertuples():
    if r.pmcid in scanned: st, note = "scanned_fulltext_no_usable_rows", f"PMC full text scanned, {scanned[r.pmcid]} validated variant tokens"
    elif r.pmcid: st, note = "screened_abstract_fulltext_not_nAChR_mutational", "PMC text fetched, failed nAChR/mutation filter"
    else: st, note = "screened_abstract_only", "no PMC text; title/abstract screened"
    rows.append(dict(pmid=r.pmid, pmcid=r.pmcid, doi=r.doi, title=r.title[:140], status=st, date=D, notes=note))
DETAIL = {  # detailed manual review outcomes
 "38583864": ("rows_added", "5 rows alpha4 T261L/I/V/A (+beta2 N215V dropped by numbering QA); alpha4 numbering = legacy +32 (T261 = precursor T293)"),
 "39120784": ("rows_added", "5 rows rat alpha9/alpha10 E->Q (TEVC EC50 table)"),
 "24177919": ("rows_added", "3 rows rat alpha7 D42A/D44A/K46A"),
 "42386970": ("reviewed_corroboration", "10 CMS mutants, all already in table with the same label (10/10 agree)"),
 "27649498": ("rows_added", "alpha1 Y233N GOF added (Y233H, V275M already present)"),
 "28797116": ("rows_added", "human alpha7 F187S LOF + rat alpha7 L119D LOF (adjudicates old NNE); other mutants in grey zone"),
 "31951367": ("reviewed_no_usable_rows", "Cys mutations tested in a Cys-min multi-mutant background"),
 "19627445": ("reviewed_no_usable_rows", "alpha7 cytosolic loop: expression/assembly readout, no channel function"),
 "30414940": ("reviewed_no_usable_rows", "alpha4 serines: surface upregulation in neurons, no channel function"),
 "34028590": ("reviewed_no_usable_rows", "alpha7 tyrosine phosphorylation single-channel; no variant-level labels"),
 "32504635": ("reviewed_grey_zone", "beta1 P248T/A/G burst 0.45-0.70x WT = grey zone, dropped by label rules"),
 "30635369": ("reviewed_numbering", "S266E/L262T recovered by same-paper frame vote (numbering_resolutions_v3.csv)"),
 "35679899": ("rows_added", "human muscle AChR M4/aromatic Ala scan (Tables 1,3): 12 beta/delta/epsilon NNE rows + delta F291A frame vote; plus5 (pending_hunt_20261214c.csv)"),
 "26698174": ("reviewed_no_usable_rows", "R209/D138 pairs are double mutants without current"),
 "29497086": ("rows_added", "alpha1 F227V/Y/W/K/E NNE + F227L LOF from Results text (Table S3)"),
 "29367459": ("rows_added", "epsilon D138R, R218D = no detectable single-channel current (plus5, pending_hunt_20261214b.csv)"),
 "24085295": ("reviewed_no_usable_rows", "alpha6 mutants on a background that never expresses: no baseline"),
 "11435464": ("reviewed_no_usable_rows", "variants cited from other papers"),
 "30809122": ("reviewed_no_usable_rows", "CHRNA2 I279N/I297F already in table via 16826524/25770198"),
 "20837638": ("reviewed_no_usable_rows", "proline insertion mutants: no extractable labels beyond rows already in table"),
 "36891870": ("reviewed_no_usable_rows", "extra variants only cited"),
}
DETAIL.update({
 "32527728": ("rows_added", "human alpha1 M4 Ala scan, JBC 2020 Tables 1+3: 16 rows incl. T422A LOF, L410A/L411A/H408A/Y401A/C418A/Y277A NNE (plus5, pending_hunt_20261214c.csv); 10 others already in candidates_jbc2020.csv"),
 "43104092": ("rows_added", "2026 Nat Struct Mol Biol muscle AChR structure: only beta L9'S GOF has a text label (pending_hunt_20261214d.csv); CMS mutants cited from older work; open-time effects of gamma T316A/G461A/E not quantified in text"),
 "24804708": ("reviewed_no_usable_rows", "CHRNB4 rare variants (alpha3beta4 / alpha4beta4): ACh EC50 NS but surface expression collapses (0.16-0.4x): no clean 3-class label"),
 "18040057": ("reviewed_corroboration", "Auerbach gating series already fully in table (gap-analysis hits were frame mismatches)"),
 "18040058": ("reviewed_corroboration", "Auerbach gating series already fully in table (all overlap rows agree)"),
 "18040059": ("reviewed_corroboration", "alpha1 Y127 19-residue series + others already in table, all agree"),
 "25080583": ("reviewed_no_usable_rows", "zebrafish delta L332P in vivo (not human/mouse/rat channel assay)"),
 "15731194": ("reviewed_no_usable_rows", "epsilon L78P single-channel kinetics already covered by other rows; no new variants"),
})
DETAIL.update({
 "22296725": ("rows_added", "Dougherty loop-B glycine paper: rat alpha7 G152K GOF (18x) + rat alpha4 K158G LOF (0.32x) from Table 1 (in raw XML <floats-group>, missed by old chunker); pending_hunt_20261214e.csv; alpha1 G153K already in table"),
 "20650284": ("reviewed_audit_flag", "alpha7 Cys scan: all rows are DOUBLE mutants on the C116S Cys-null background with a +..+++++ response score (30 table rows) -> audit flag F9; the 12 non-responders ('-') are not in the table and are not added"),
 "38132895": ("reviewed_no_usable_rows", "alpha4beta2 MA-helix Ala scan: rat alpha4 L9'A background in every construct + simultaneous alpha4/beta2 Ala pairs; no clean single variants"),
 "21683344": ("reviewed_no_usable_rows", "CHRNA4 rare variants association study, no function"),
 "24144909": ("reviewed_no_usable_rows", "alpha5 non-canonical interface: all mutants on alpha5 V9'S background, fold shifts 1-1.9"),
 "24682045": ("reviewed_no_usable_rows", "CHRNA5 rare variants in African-American smokers: sequencing/association only"),
 "26952864": ("reviewed_no_usable_rows", "CHRNA4 R336C association (Icelandic): no new function data"),
 "19066450": ("reviewed_no_usable_rows", "Torpedo beta M4 Trp scan: species out of scope"),
 "32235384": ("reviewed_no_usable_rows", "rat S286L transgenic Cx43 study; variant already in table"),
 "33030681": ("reviewed_no_usable_rows", "slow-channel CMS without repetitive CMAPs: clinical/EMG (note: earlier PMC id mapping for this PMID pointed to 27375219)"),
})
for p, (st, note) in DETAIL.items(): rows.append(dict(pmid=p, pmcid="", doi="", title="", status=st, date=D, notes=note))
pd.DataFrame(rows).to_csv(HERE / "hunt_log.csv", index=False); print(len(rows), "log rows")
