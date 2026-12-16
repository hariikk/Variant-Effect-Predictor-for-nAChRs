# Task: verify curated nAChR variant rows against their source paper (open-access full text)

Folder: C:\Users\harik\Downloads\Computational Chemistry\Variant-Effect-Predictor-for-nAChRs\datacheck\verify_haiku
You get a BATCH id (e.g. B05). Look it up in `batches.json` (list of objects with "id" and "pmids"). For EACH pmid in your batch:
1. Read `packs/<pmid>.txt` (title, abstract, full text; tables appear as `cell | cell`, captions as `CAPTION:`). Read the whole file.
2. Read `rows/<pmid>.json` = the database rows that cite this paper. Fields: row_id, species, subunit (CHRNA1 = alpha1, CHRNB1 = beta1, CHRND = delta, CHRNE = epsilon, CHRNG = gamma ...), wt (wild-type aa), reported_pos (residue number as printed in the source paper, may be null), mapped_pos (number after our re-mapping to a reference numbering - may differ from the paper), mut (mutant aa), db_label, technique, pathology, all_pmids.
3. For every row decide what THIS PAPER says about exactly that substitution in that subunit (species as given). Use ONLY the paper text, never outside knowledge. Judge by `wt`/`mut` letters plus reported_pos (the paper's own numbering; mapped_pos is only a hint). Rows with several pmids: judge only against this paper.
4. Write ONE file `verdicts/<pmid>.json` = JSON list, one object per row, same row_id, exactly these keys:
   - "row_id": int
   - "found": "exact" (substitution named in the paper with matching subunit+species; wt/mut letters match) | "renumbered" (same wt->mut found but at a different residue number than reported_pos/mapped_pos; give it in paper_name) | "position_only" (residue discussed but not this substitution) | "absent" (nothing about it)
   - "paper_name": the variant as the paper writes it (e.g. "alpha1 E45R") or ""
   - "paper_effect": "GOF" | "LOF" | "NNE" | "unclear"
   - "agree": "yes" | "no" | "unclear"  (db_label vs paper_effect; db_label "No net effect" == NNE; "unclear"/"absent"/"position_only" rows -> "unclear")
   - "compound": true if the paper only tested it combined with another mutation, false if single point mutant, null if unclear
   - "pharm": true if the paper reports only a change in DRUG pharmacology (antagonist / toxin / PAM / allosteric-modulator sensitivity) and nothing on receptor function itself, else false
   - "quote": <=30 words copied VERBATIM from the paper that supports your decision, or ""
   - "note": <=20 words
   Write valid JSON (no comments, no trailing commas, escape quotes). Greek letters / special characters may stay as they are.

Label definitions (the project's):
- GOF = gain of function: agonist sensitivity increased (lower EC50), desensitization slowed, open probability / gating efficacy increased, larger or longer currents or channel openings, slow-channel syndrome, constitutive activity.
- LOF = loss of function: current reduced or abolished, EC50 increased, gating impaired, fast-channel syndrome, reduced expression / surface trafficking / binding, no functional receptors.
- NNE = no net effect: behaves like wild type / not significantly different.
Rules: be conservative. If the paper gives numbers but no clear direction, or only a mixed result (e.g. EC50 shifted one way, current the other), answer "unclear". When reading EC50 tables remember: higher EC50 = LOWER sensitivity (LOF-like), lower EC50 = higher sensitivity (GOF-like). A mutant that is simply "not expressed / non-functional" is LOF. Ligand-binding-only changes (affinity) are not by themselves GOF/LOF unless the paper frames them as reduced/enhanced function.

When all pmids of the batch are done reply with ONE line: `<batch id>: <n papers> papers, <n rows> rows, agree=<yes>/<no>/<unclear>` and nothing else. Do not paste verdicts into the reply. Do not modify any file except `verdicts/<pmid>.json`.
