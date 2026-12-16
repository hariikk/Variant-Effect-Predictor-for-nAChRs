# -*- coding: utf-8 -*-
"""Patch Run 50 wording, then append Run 51 (ET in official pipeline, feature pruning, cys-loop+ET, binary GOF/LOF)."""
import glob, json, re, sys
import nbformat, numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
f4 = lambda x: f"{x:.4f}"; f3 = lambda x: f"{x:.3f}"
def table(head, rows): return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|"] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])
nb = nbformat.read("results.ipynb", as_version=4)
# --- wording patches on the Run 49-50 cell (last cell) ---
c = nb.cells[-1]; s = c.source
assert "## Run 50" in s
s = s.replace("but does nothing for CatBoost/ExtraTrees/ensembles (their balanced class weights already do it), so it is not needed once a regularised model is used.",
              "but does nothing for CatBoost, ExtraTrees or the soft-vote ensemble (the mechanism was not investigated), so it is not needed once a regularised model is used.")
s = s.replace("so this is not a lucky pick: the Optuna spaces (learning rate down to 1e-3 with 50 iterations, RF depth <= 8) plus a noisy 600-row inner objective select poorer models than a sensible default.",
              "so this is not a lucky pick. Likely cause (not isolated): the Optuna spaces (learning rate down to 1e-3 with 50 iterations, RF depth <= 8) plus a noisy 600-row inner objective select poorer models than a sensible default.")
c.source = s

# --- Table A: ET in the official nested-Optuna pipeline ---
rows = []
for f in sorted(glob.glob("results/et_pipeline/paper_cv_summary_*.csv")):
    for r in pd.read_csv(f).itertuples(): rows.append((r.condition, r.macro_f1_mean, r.micro_f1_mean, r.mcc_mean, r._asdict()["f1_LOF_mean"], r._asdict()["_16"] if False else None))
tA = []
for f in sorted(glob.glob("results/et_pipeline/paper_cv_summary_*.csv")):
    d = pd.read_csv(f)
    for _, r in d.iterrows():
        tA.append([r.condition.replace(' | ', ' / '), f4(r.macro_f1_mean), f4(r.micro_f1_mean), f4(r.mcc_mean), f3(r["f1_LOF_mean"]), f3(r["f1_No net effect_mean"]), f3(r["f1_GOF_mean"])])
order = {"paper": 0, "subunit": 1, "standard": 2}; tA.sort(key=lambda r: (order[r[0].split(" / ")[0]], r[0]))
# --- Table B: pruning ---
pr = json.load(open("results/et_pruned.json"))
tB = []
for mode in ("paper", "subunit", "standard"):
    for nm in ["all 82", "drop cons+struct", "drop cons+struct+allo", "drop cons+struct+physico", "core: positional+subst+esm_emb+esm2+gating"]:
        a = np.array(pr[f"s0-9|{mode}|{nm}"]); b = np.array(pr[f"s10-19|{mode}|{nm}"])
        tB.append([mode, nm, f4(a[:, 0].mean()), f4(b[:, 0].mean()), f4(np.r_[a[:, 1], b[:, 1]].mean())])
# --- Table C: pruned + extras ---
pp = json.load(open("results/et_pruned_plus.json"))
tC = []
for nm in ["pruned 72", "+ ddG", "+ paralog", "+ deep orth", "+ deep17", "+ GO+tissue+PPI", "+ PPI", "+ ddG + paralog"]:
    a = np.array(pp[f"s0-9|{nm}"]); b = np.array(pp[f"s10-19|{nm}"])
    tC.append([nm, f4(a[:, 0].mean()), f4(b[:, 0].mean()), f4(np.r_[a[:, 1], b[:, 1]].mean()), f3(np.r_[a[:, 3], b[:, 3]].mean())])
# --- Table D: cys-loop + ET ---
cl = json.load(open("results/cysloop_et.json"))
tD = [[k.replace("|", " / "), f4(np.mean(np.array(v)[:, 0])), f4(np.mean(np.array(v)[:, 1])), f3(np.mean(np.array(v)[:, 3]))] for k, v in cl.items()]
# --- Table E: binary ---
bj = json.load(open("results/binary_gof_lof.json"))
tE = [[k.replace("|", " / "), *[f3(np.mean(np.array(v)[:, i])) for i in range(4)]] for k, v in bj.items()]

md = f"""## Run 51 — ExtraTrees in the official pipeline, feature pruning, cys-loop + ET, binary GOF vs LOF

### Table 1 — ExtraTrees (registry model `extra_trees`, Optuna over min_samples_leaf 2-8 and max_features) inside the official nested-CV pipeline, 10 seeds, 10 trials
{table(["condition", "macro-F1", "micro-F1", "MCC", "F1 LOF", "F1 NNE", "F1 GOF"], tA)}

Reference, same pipeline with the old models (10 seeds): RF 0.4815 / CatBoost 0.4583 (paper), 0.628 / 0.625 (random), 0.479 / 0.499 (gene-grouped). ExtraTrees recovers +0.013 / +0.025 / +0.025 over RF but still trails fixed ExtraTrees (0.511 / 0.646 / 0.546): Optuna tuning itself costs ≈ 0.02 on 763 rows. ddG adds ≤ +0.007.

### Table 2 — which feature groups does fixed ExtraTrees need? (macro-F1; seeds 0-9 | fresh seeds 10-19; micro-F1 averaged over both)
{table(["CV", "feature set", "macro (seeds 0-9)", "macro (seeds 10-19)", "micro (20 seeds)"], tB)}

Dropping the weak 3-species conservation block and the 7 core-structure features raises paper-grouped macro-F1 by ≈ +0.02 (paired p < 0.001 on both seed sets) but costs −0.008 to −0.012 under leave-one-gene-out (they are what lets the model say something about an unseen gene) and is neutral under random CV. So the pruned set is the right choice for "new variant in a known gene from a new study" and the full set for "variant in a gene with no labels".

### Table 3 — extra blocks on top of the pruned 72-feature set (paper CV, ExtraTrees)
{table(["feature set", "macro (seeds 0-9)", "macro (seeds 10-19)", "micro (20 seeds)", "NNE F1"], tC)}

Nothing helps: ddG ≈ 0, paralog/orth conservation −0.004 to −0.007, GO/tissue/PPI −0.026 (gene-level descriptors; under paper CV they probably let the model memorise gene = label — not isolated).

### Table 4 — GABRB3 cys-loop training-only augmentation re-tested with fixed models (paper CV, 10 seeds, gold test rows only)
{table(["model / rows added", "macro-F1", "micro-F1", "NNE F1"], tD)}

ExtraTrees gains +0.003 with the 18 well-aligned rows (paired p=0.02) and nothing with all 49; CatBoost loses 0.005 with 18. No robust effect (consistent with Run 47).

### Table 5 — binary GOF vs LOF (NNE rows removed), fixed ExtraTrees, 10 seeds; comparable to the ion-channel literature
{table(["CV / model", "AUROC", "balanced acc.", "MCC", "macro-F1"], tE)}

"3class->binary" scores the 3-class model on the same effect rows through P(GOF)/(P(GOF)+P(LOF)). Under paper-grouped CV the direction call is AUROC 0.72-0.73, balanced accuracy 0.65; under random CV 0.84 / 0.74. (Bosselmann et al. report AUROC 0.76 / balanced accuracy 0.72 for K-channels under random nested CV.)

Sanity checks: ExtraTrees with shuffled labels under paper CV scores macro-F1 0.330 ± 0.017 (chance), so the ExtraTrees gain is not a leak.

### Takeaways (Run 51)
- Best honest paper-grouped numbers so far: fixed ExtraTrees on 72 features 0.529-0.532 macro-F1 (micro 0.56, NNE F1 0.45, GOF 0.47, LOF 0.65) vs the old Run-45 headline 0.47. Selecting the pruned set after one ablation is mildly optimistic; it replicates on 10 fresh seeds but not on fresh data.
- Everything that looked like a feature win in earlier runs (GO/tissue/PPI, conservation) is split-specific: it helps random CV or leave-one-gene-out and hurts or does nothing under paper CV.
- Recommended reporting: paper-grouped CV as headline (macro-F1 with micro-F1, MCC, balanced accuracy, per-class F1, always-LOF baseline), random CV for literature comparability, leave-one-gene-out for new-gene use, binary GOF/LOF AUROC for direct comparison with Bosselmann/Heyne.
"""
nb.cells.append(nbformat.v4.new_markdown_cell(md))
nbformat.write(nb, "results.ipynb")
print("ok", len(nb.cells))
