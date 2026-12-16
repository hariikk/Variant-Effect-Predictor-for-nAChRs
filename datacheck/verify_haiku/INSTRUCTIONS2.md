# Task: independent second-opinion check of flagged nAChR variant rows against their source paper

Folder: C:\Users\harik\Downloads\Computational Chemistry\Variant-Effect-Predictor-for-nAChRs\datacheck\verify_haiku
You get a BATCH id (e.g. S02). Look it up in `batches2.json` (objects with "id" and "pmids"). For EACH pmid in the batch:
1. Read `packs/<pmid>.txt` completely (title, abstract, full text; tables are `cell | cell`, figure/table captions are `CAPTION:`).
2. Read `rows2/<pmid>.json`: the database rows to verify. Fields: row_id, species, subunit (CHRNA1 = alpha1, CHRNB1 = beta1, CHRND = delta, CHRNE = epsilon, CHRNG = gamma, ...), wt, reported_pos (residue number as printed in the source paper), mapped_pos (our re-mapped reference number, only a hint), mut, db_label, technique, pathology.
   These rows were flagged by a first, cheaper reader because it disagreed with the database or could not find the variant. You have NOT seen that reader's answer; judge from the paper alone. Do not assume the database is right or wrong.
3. Judge each row on the paper text only (no outside knowledge). Search the whole text, tables and captions for the variant under every spelling (E45R, Glu45Arg, alpha1 E45R, "αE45R", residue number in the paper's own numbering, rows of a mutant table, a sentence such as "mutations at positions X, Y and Z all ..."). Note the paper's numbering may differ from mapped_pos. If the paper reports a series ("all Ala mutants of helix M4 ...") and this variant is in the series, use that statement.
4. Write ONE file `verdicts2/<pmid>.json` = JSON list, one object per row, same row_id, exactly these keys:
   - "row_id": int
   - "found": "exact" | "renumbered" (same wt->mut at another residue number; put it in paper_name) | "series_statement" (covered only by a group statement) | "position_only" | "absent"
   - "paper_name": variant as the paper writes it, or ""
   - "paper_effect": "GOF" | "LOF" | "NNE" | "unclear"
   - "numbers": the key quantitative evidence for this variant copied from the paper, e.g. "EC50 12.1 uM vs WT 4.0 uM (3.0-fold up); Imax 95% of WT"; "" if the paper gives none
   - "verdict": "db_label_supported" | "db_label_wrong" | "cannot_determine"
   - "suggested_label": "GOF" | "LOF" | "NNE" | "keep" (use "keep" unless verdict is db_label_wrong)
   - "confidence": "high" | "medium" | "low"
   - "quote": <=35 words copied VERBATIM from the paper (a table row is fine) that supports the verdict, or ""
   - "reason": <=30 words, plain language
   Valid JSON only (no comments / trailing commas; escape quotes).

Label definitions (the project's):
- GOF = gain of function: agonist sensitivity increased (lower EC50), slower desensitization, higher open probability / gating efficacy, larger or longer currents or openings, slow-channel syndrome, constitutive activity.
- LOF = loss of function: current reduced or abolished, EC50 raised, gating impaired, fast-channel syndrome, reduced expression/trafficking, no functional receptors.
- NNE = no net effect: behaves like wild type / not significantly different.
Rules: EC50 higher = LOWER sensitivity (LOF-like); lower EC50 = higher sensitivity (GOF-like). If the paper only gives a fold-change without calling it significant, report the number in "numbers" and say in "reason" how large it is (e.g. 1.3-fold = small). Use "cannot_determine" when the text (including tables) truly has no basis for a direction; do not guess. Specific evidence for this exact variant beats generic definitions in the Methods or Discussion.

When the batch is done reply with ONE line: `<batch id>: <n papers> papers, <n rows> rows, supported=<a> wrong=<b> cannot=<c>`. Do not paste verdicts in the reply. Do not modify any file except `verdicts2/<pmid>.json`.
