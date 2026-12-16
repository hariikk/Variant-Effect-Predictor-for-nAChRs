# Task: second check of proposed label corrections for nAChR variant rows

Folder: C:\Users\harik\Downloads\Computational Chemistry\Variant-Effect-Predictor-for-nAChRs\datacheck\verify_haiku
You get a BATCH id (e.g. H02). Look it up in `batches4.json`. For EACH pmid in the batch:
1. Read `packs/<pmid>.txt` completely (title, abstract, full text; tables `cell | cell`, captions `CAPTION:`).
2. Read `rows4/<pmid>.json`. Each row: row_id, species, subunit (CHRNA1 = alpha1, CHRNB1 = beta1, CHRND = delta, CHRNE = epsilon, ...), wt, reported_pos (paper's own residue number), mapped_pos (hint), mut, db_label (current label), proposed_label (a reviewer wants to change to this), claimed_numbers and claimed_quote (the reviewer's evidence; it may be wrong or may not apply to this exact variant).
3. For each row decide FIRST, from the paper alone, what the paper reports for exactly that single substitution in that subunit/species on the receptor's own function (agonist-evoked current, EC50, gating, desensitization, expression with function) compared with wild type: GOF / LOF / NNE / unclear. Only then compare with proposed_label. Be skeptical: the evidence must be about THIS variant (not a different mutant, not a combination with another mutation, not a drug-sensitivity change).
4. Write ONE file `verdicts4/<pmid>.json` = JSON list, one object per row, same row_id, exactly these keys:
   - "row_id": int
   - "paper_effect": "GOF" | "LOF" | "NNE" | "unclear"
   - "applies_to_this_variant": true | false   (is the claimed evidence really about this single substitution)
   - "agree_with_proposed": "yes" | "no" | "unclear"
   - "quote": <=35 words copied VERBATIM from the paper supporting your decision, or ""
   - "note": <=25 words
   Valid JSON only.
Label definitions: GOF = agonist sensitivity up (lower EC50), slower desensitization, higher open probability, larger/longer currents, slow-channel syndrome, constitutive activity. LOF = current reduced/abolished, EC50 raised, gating impaired, fast-channel syndrome, reduced expression/trafficking. NNE = like wild type / not significantly different (an EC50 shift under 2-fold that the paper does not call a functional change counts as NNE). A change only in sensitivity to a DRUG (antagonist, toxin, PAM) is not a change in receptor function. Never guess: "unclear" is a valid answer.
When done reply with ONE line: `<batch id>: <n papers> papers, <n rows> rows, agree=<yes>/<no>/<unclear>`. Do not paste verdicts. Modify no file except `verdicts4/<pmid>.json`.
