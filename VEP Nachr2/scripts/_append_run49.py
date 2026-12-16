# -*- coding: utf-8 -*-
"""Append Runs 49-50 (deep conservation / paralog / label transfer / ddG; decision weights; fixed-HP; ExtraTrees; families; per-gene)."""
import glob, json, re, sys
import nbformat, numpy as np, pandas as pd
sys.path.insert(0, ".")
from vep_nachr2.stats import paired_greater
sys.stdout.reconfigure(encoding="utf-8")
f3 = lambda x: f"{x:.3f}"; f4 = lambda x: f"{x:.4f}"
def table(head, rows): return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|"] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])

# ---- Table 1: nested-Optuna pipeline arms (10-seed paper confirmation) ----
a = pd.read_csv("results/deep_conservation_10s/arms_summary.csv")
t1 = [[r.arm, r.model, f4(r.macro), f4(r.micro), f3(r.NNE), ("%+.4f (p=%.3f)" % (r.d_macro, r.p)) if r.d_macro == r.d_macro else "—"] for r in a.sort_values(["model", "arm"]).itertuples()]
a5 = pd.read_csv("results/deep_conservation/arms_summary.csv"); a5 = a5[a5["mode"] == "standard"]
t1s = [[r.arm, r.model, f4(r.macro), ("%+.4f (p=%.2f)" % (r.d_macro, r.p)) if r.d_macro == r.d_macro else "—"] for r in a5.sort_values(["model", "arm"]).itertuples()]
lt = pd.concat([pd.read_csv(f) for f in glob.glob("results/label_transfer/paper_cv_summary_p*.csv")])
base5 = {"random_forest": 0.4736, "catboost": 0.4582}
t_lt = [[r.condition.replace("paper | ", ""), r.model, f4(r.macro_f1_mean), "%+.4f" % (r.macro_f1_mean - base5[r.model])] for r in lt.sort_values(["model", "condition"]).itertuples()]

# ---- Table 2: ddG vs class ----
t = pd.read_csv("data/processed/thermompnn_ssm.csv"); t["key"] = t.gene + "|" + t.ref_pos.astype(str) + "|" + t.mt
import vep_nachr2.data.loader as L
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="final_mapped.xlsx")); df = df.reset_index(drop=True)
d = dict(zip(t.key, t.ddG_pred)); df["ddg"] = [d.get(f"{g}|{p}|{m}", np.nan) for g, p, m in zip(df.subunit, df.position, df.variant_aa)]
from scipy import stats
grp = {e: df[df.effect == e].ddg.dropna() for e in ["LOF", "No net effect", "GOF"]}
t2 = [[e, len(v), f3(v.mean()), f3(v.median())] for e, v in grp.items()]
p_ln = stats.mannwhitneyu(grp["LOF"], grp["No net effect"])[1]; p_lg = stats.mannwhitneyu(grp["LOF"], grp["GOF"])[1]

# ---- Table 3: decision weights ----
dw = {m: json.load(open(f"results/decision_weights_{m}.json")) for m in ("rf", "cb")}
t3 = []
for m, nm in (("rf", "RF 300 trees, balanced_subsample"), ("cb", "CatBoost 300 it, depth 6, Balanced")):
    for mode in ("paper", "subunit", "standard"):
        v = dw[m][mode]; t3.append([nm, mode, f4(v["base"]), f4(v["tuned"]), "%+.4f (p=%.4f)" % (v["delta"], v["p"]), f"{v['base_micro']:.4f} → {v['tuned_micro']:.4f}", f"{v['b_NNE']:.3f} → {v['t_NNE']:.3f}"])

# ---- Table 4: fixed configs vs nested Optuna (paper CV) ----
liv = [l.split() for l in open("logs/liv_cb.out", encoding="utf-8") if " macro " in l]
cbrows = sorted([(" ".join(x[:4]), float(x[5]), float(x[9])) for x in liv if x[0] == "cb"], key=lambda z: -z[1])
t4 = [[n, f4(m), f4(mi)] for n, m, mi in cbrows[:6]] + [["…", "", ""]] + [[n, f4(m), f4(mi)] for n, m, mi in cbrows[-2:]]
rfl = [l.split() for l in open("logs/liv_rf.out", encoding="utf-8") if " macro " in l]
t4rf = [[" ".join(x[:-6]), f4(float(x[-5])), f4(float(x[-1]))] for x in rfl]

# ---- Table 5: nested small-grid / ensembles ----
ng = {}
for f in glob.glob("results/nested_grid_*.json"):
    ng[f.split("nested_grid_")[1][:-5]] = json.load(open(f))
def grab(key, mode):
    r = ng[key][mode]; o = [np.mean(r["macro"]), np.mean(r["micro"]), np.mean(r["f1_LOF"]), np.mean(r["f1_NNE"]), np.mean(r["f1_GOF"])]
    return o, (np.mean(r["macro_w"]) if "macro_w" in r else None), (np.mean(r["micro_w"]) if "micro_w" in r else None)
def parse_log(path):
    out = {}
    for l in open(path, encoding="utf-8"):
        m = re.match(r"(\w+) MACRO ([\d.]+) micro ([\d.]+) \| LOF ([\d.]+) NNE ([\d.]+) GOF ([\d.]+)(?: \| weighted macro ([\d.]+) micro ([\d.]+))?", l)
        if m: out[m.group(1)] = [float(x) if x else None for x in m.groups()[1:]]
    return out
LG = {"RF (min_samples_leaf 1/3/5/8)": ["lv_rf"], "CatBoost (4 configs)": ["lv_cb"], "ExtraTrees (8 configs)": ["lv_et", "lv_et_sub"], "Soft vote CB+ET+RF": ["lv_ens", "lv_ens_sub"]}
t5 = []
for nm, files in LG.items():
    d_ = {}
    for f in files: d_.update(parse_log(f"logs/{f}.out"))
    for mode in ("paper", "standard", "subunit"):
        if mode in d_:
            v = d_[mode]; t5.append([nm, mode, f4(v[0]), f4(v[1]), f3(v[2]), f3(v[3]), f3(v[4]), (f4(v[5]) if v[5] else "—")])
v1 = parse_log("logs/lv_ens_s10.out")["paper"]; v2 = parse_log("logs/lv_et_s10.out")["paper"]
valid = [["Soft vote CB+ET+RF, seeds 10-19 (fresh)", "paper", f4(v1[0]), f4(v1[1]), f4(v1[5])], ["ExtraTrees nested grid, seeds 10-19 (fresh)", "paper", f4(v2[0]), f4(v2[1]), "—"]]
ng = {"et_base_w": json.load(open("results/nested_grid_et_base_w.json"))}

# baselines of the old pipeline (nested Optuna, 10 seeds, paper): from deep_conservation_10s
b = a[a.arm == "82-feat baseline"].set_index("model")
# paired: ET nested grid vs old RF Optuna baseline, seeds 0-9, paper
ps = json.load(open("results/deep_conservation_10s/paper_cv_perseed_c1.json"))
old_rf = np.array(ps["paper | 82-feat baseline|random_forest"]["macro_f1"]); et = np.array(ng["et_base_w"]["paper"]["macro"])
_, p_et = paired_greater(et, old_rf)

# ---- Table 6: ET arms ----
e = pd.read_csv("results/et_arms_summary.csv")
def etrows(mode):
    x = e[e["mode"] == mode]; base = x[x.arm == "82-feat baseline"].iloc[0]
    return [[r.arm, f4(r.macro), f4(r.micro), f3(r.NNE), ("%+.4f (p=%.3f)" % (r.d, r.p)) if r.p == r.p else "—"] for r in x.itertuples()]
# ---- Table 7: families ----
fam = {}
for f in glob.glob("results/families_p*of5.json"): fam.update(json.load(open(f)))
names = sorted({k.split("|")[1] for k in fam})
t7 = []
for n in names:
    row = [n]
    for mode in ("paper", "subunit", "standard"):
        v = np.array(fam.get(f"{mode}|{n}", [[np.nan, np.nan]])); row.append(f4(v[:, 0].mean()) if v.size and not np.isnan(v[:, 0].mean()) else "—")
    t7.append(row)
t7.sort(key=lambda r: -float(r[1]) if r[1] != "—" else 0)
# ---- Table 8: per-gene ----
pg = pd.read_csv("results/per_gene_ens_paper.csv")
t8 = [[r.gene, r.n, f"{r.LOF}/{r.NNE}/{r.GOF}", f3(r.acc), f3(r.gene_majority_acc), *(f3(getattr(r, c)) if getattr(r, c) == getattr(r, c) else "—" for c in ("AUC_LOF", "AUC_NNE", "AUC_GOF"))] for r in pg.itertuples()]

md = f"""## Run 49 — Deep conservation, paralog features, label transfer, ThermoMPNN ddG (paper-grouped CV, 763 rows)

New feature blocks (all label-free except the label-transfer one, which is computed inside each training split):
- `orth_*` (10): ~140-260 vertebrate orthologs per gene from Ensembl Compara aligned to the human protein; Henikoff-weighted wt/mutant frequency, entropy, log-odds, BLOSUM profile score, gap fraction, non-mammal-only frequencies, +-4 window conservation.
- `par_*` (7): the same statistics over 45 human cys-loop paralogs (other CHRN, GABA-A, GlyR, 5-HT3) weighted by identity.
- ddG (4): ThermoMPNN site-saturation ddG on the project's PDB chains (single-chain context, GPU). LOF vs No-net-effect differ (median {grp['LOF'].median():.2f} vs {grp['No net effect'].median():.2f}, Mann-Whitney p={p_ln:.1g}); LOF vs GOF p={p_lg:.2f}.
- label transfer: same-gene neighbours (+-3 aa) and paralog-aligned partners' label fractions, from training rows only (own paper excluded for training queries under paper CV).

### Table 1 — nested-Optuna pipeline, paper CV, 10 seeds (RF / CatBoost, 10 trials)
{table(["arm", "model", "macro-F1", "micro-F1", "NNE F1", "Δ macro vs baseline (paired p)"], t1)}

Same arms under random CV (5 seeds):
{table(["arm", "model", "macro-F1", "Δ macro vs baseline (paired p)"], t1s)}

### Table 2 — label-transfer features, paper CV, 5 seeds (baseline RF 0.4736 / CatBoost 0.4582 at the same seeds)
{table(["arm", "model", "macro-F1", "Δ vs baseline"], t_lt)}

### Table 3 — ThermoMPNN ddG by class (763 rows, 92% coverage)
{table(["class", "n", "mean ddG", "median ddG"], t2)}

### Takeaways (Run 49)
- Deep orthologs add nothing. Paralog features help CatBoost a little (+0.014, p=0.018) and RF not at all (+0.0005); the effect disappears under random CV. With ExtraTrees (Table 8) they are flat to negative. Label transfer is inconsistent (±0.01).
- ddG separates LOF from NNE as predicted by the stability literature but adds ≈ +0.006 macro-F1 to ExtraTrees under paper CV (p=0.007) and nothing elsewhere.
- Position (gene one-hot + normalised position) is by far the strongest feature group (dropping it costs 0.036 under paper CV, 0.060 random CV, 0.070 leave-one-gene-out).

## Run 50 — The tuning protocol, not the features, was the bottleneck

### Table 4 — post-hoc per-class decision multipliers (nested, leak-free: multipliers chosen on out-of-fold probabilities of the training rows only; 10 seeds, fixed models)
{table(["model", "CV", "macro (no weights)", "macro (weights)", "Δ (paired p)", "micro", "NNE F1"], t3)}

### Table 5 — fixed (un-tuned) CatBoost configs, paper CV, 5 seeds (best 6 / worst 2 of 24) and RF
{table(["config", "macro-F1", "micro-F1"], t4)}
{table(["RF / ET config", "macro-F1", "micro-F1"], t4rf)}
For comparison the nested-Optuna CatBoost scores 0.4583 and nested-Optuna RF 0.4815 (10 seeds). Every fixed CatBoost config with `auto_class_weights=Balanced` scores 0.50-0.51, so this is not a lucky pick: the Optuna spaces (learning rate down to 1e-3 with 50 iterations, RF depth <= 8) plus a noisy 600-row inner objective select poorer models than a sensible default.

### Table 6 — nested small-grid selection (unbiased): inner loop picks the config on training rows only; 10 seeds (seeds 0-9)
{table(["model family", "CV", "macro-F1", "micro-F1", "F1 LOF", "F1 NNE", "F1 GOF", "macro with decision weights"], t5)}

Fresh-seed validation (seeds 10-19, same data, new splits):
{table(["model", "CV", "macro-F1", "micro-F1", "macro with weights"], valid)}

ExtraTrees (nested grid, paper CV) vs the old nested-Optuna RF, paired by seed: {np.mean(et):.4f} vs {np.mean(old_rf):.4f}, p={p_et:.4f}.

### Table 7 — model-family sweep with fixed regularised defaults (macro-F1, 5 seeds)
{table(["model", "paper CV", "leave-one-gene-out", "random CV"], t7)}

### Table 8 — ExtraTrees (min_samples_leaf 3) feature arms and ablations, 10 seeds. Exploratory: many arms.
Paper-grouped CV:
{table(["arm", "macro-F1", "micro-F1", "NNE F1", "Δ vs baseline (paired p)"], etrows("paper"))}

Random CV:
{table(["arm", "macro-F1", "micro-F1", "NNE F1", "Δ vs baseline (paired p)"], etrows("standard"))}

Leave-one-gene-out:
{table(["arm", "macro-F1", "micro-F1", "NNE F1", "Δ vs baseline (paired p)"], etrows("subunit"))}

### Table 9 — per-gene check (type-2 circularity), soft vote CB+ET+RF, paper CV, 5 seeds
Accuracy vs "always the gene's training-majority class" and within-gene one-vs-rest AUC (threshold-free).
{table(["gene", "n", "LOF/NNE/GOF", "acc", "gene-majority acc", "AUC LOF", "AUC NNE", "AUC GOF"], t8)}

### Takeaways (Run 50)
- Replacing nested Optuna by a small a-priori grid over regularised tree ensembles raises the honest paper-grouped macro-F1 from 0.46-0.48 to ≈ 0.50-0.51 (ExtraTrees best), random CV from 0.63 to 0.64-0.66 and leave-one-gene-out from 0.48-0.50 to 0.52-0.55. micro-F1 rises too (paper CV 0.52 → 0.54).
- The decision-multiplier trick lifts a plain RF by +0.038 under paper CV (NNE F1 0.27 → 0.42, micro −0.007) but does nothing for CatBoost/ExtraTrees/ensembles (their balanced class weights already do it), so it is not needed once a regularised model is used. The earlier +0.016 for the ensemble (seeds 0-9) did not replicate on seeds 10-19.
- Choosing the configs a priori after seeing sweep results is mildly optimistic; the nested small-grid and the fresh-seed re-run are the clean numbers. All three CV protocols agree on the ranking, and features added nothing beyond ±0.01 once the model is regularised.
- The per-gene table shows the aggregate is carried by CHRNA7 / CHRNA1 / CHRNB1 / CHRNE; CHRNA4 and CHRNB4 are at or below chance for NNE/LOF.
"""
nb = nbformat.read("results.ipynb", as_version=4)
nb.cells.append(nbformat.v4.new_markdown_cell(md))
nbformat.write(nb, "results.ipynb")
print("ok", len(nb.cells)); print(md[:600])
