# Task: is this paper usable training data for the flagged nAChR variant rows?

Folder: C:\Users\harik\Downloads\Computational Chemistry\Variant-Effect-Predictor-for-nAChRs\datacheck\verify_haiku
You get a BATCH id (e.g. U02). Look it up in `batches3.json` (objects with "id" and "pmids"). For EACH pmid in the batch:
1. Read `packs/<pmid>.txt` completely (title, abstract, full text; tables are `cell | cell`, captions are `CAPTION:`).
2. Read `rows3/<pmid>.json`: database rows citing this paper (fields: row_id, species, subunit [CHRNA1 = alpha1, CHRNB1 = beta1, CHRND = delta, CHRNE = epsilon, CHRNG = gamma ...], wt, reported_pos = residue number as printed in the paper, mapped_pos = hint only, mut, db_label, technique, pathology).
   A first reader could not give a clear verdict for these rows. You have not seen its answer. Judge from the paper only (no outside knowledge).
3. The question for each row: does this paper contain DATA THAT CAN SERVE AS A TRAINING LABEL for this exact substitution, i.e. does it report the effect of that single point mutation on the RECEPTOR'S OWN FUNCTION (agonist-evoked current, EC50/sensitivity to the natural agonist, gating/open probability/kinetics, desensitization, surface expression with function, constitutive activity), compared with wild type? Search text, tables and captions under every spelling (E45R, Glu45Arg, alpha1 E45R, residue number in the paper's own numbering, a table row, a sentence about a series of mutants).
4. Write ONE file `verdicts3/<pmid>.json` = JSON list, one object per row, same row_id, exactly these keys:
   - "row_id": int
   - "usable": "yes" | "no"   (yes = the paper gives a defensible receptor-function direction for this single substitution)
   - "paper_effect": "GOF" | "LOF" | "NNE" | "unclear"
   - "db_supported": "yes" | "no" | "unclear"   (is db_label consistent with the paper; db "No net effect" == NNE)
   - "why_unusable": "" if usable, else exactly one of: "drug_pharmacology_only" (only sensitivity to an antagonist / toxin / PAM / allosteric drug changes) | "compound_only" (only tested combined with another mutation or in a chimera/concatemer where the single effect is not separable) | "binding_only" (ligand binding / affinity only, no function) | "no_functional_data" (structure, MD, conservation, expression only, or variant merely mentioned) | "mixed_or_conflicting" (data point in opposite directions, or depend on conditions such as stoichiometry or background) | "variant_not_in_text" | "other"
   - "recommend": "keep" (db label fine) | "relabel" (paper clearly supports a different label) | "drop" (no defensible receptor-function label from this paper)
   - "suggested_label": "GOF" | "LOF" | "NNE" | "" (only when recommend is relabel; otherwise "")
   - "confidence": "high" | "medium" | "low"
   - "numbers": key quantitative evidence copied from the paper (EC50 / Imax / fold change), or ""
   - "quote": <=35 words copied VERBATIM from the paper supporting the verdict, or ""
   - "reason": <=30 words, plain language
   Valid JSON only (escape quotes, no trailing commas).

Label definitions (the project's): GOF = agonist sensitivity increased (lower EC50), slower desensitization, higher open probability / gating efficacy, larger or longer currents, slow-channel syndrome, constitutive activity. LOF = current reduced or abolished, EC50 raised, gating impaired, fast-channel syndrome, reduced expression/trafficking, no functional receptors. NNE = behaves like wild type / not significantly different.
Rules: EC50 higher = LOWER sensitivity (LOF-like). Treat an EC50 shift under 2-fold that the paper does not call a functional change as NNE. A change in the effect of a DRUG (antagonist, toxin, PAM) is not a change in receptor function. If a paper gives only drug data for this row, answer usable "no" with why_unusable "drug_pharmacology_only" and recommend "drop". Do not guess: if there is no defensible direction, usable "no".

When the batch is done reply with ONE line: `<batch id>: <n papers> papers, <n rows> rows, usable=<a> unusable=<b>`. Do not paste verdicts. Do not modify any file except `verdicts3/<pmid>.json`.
