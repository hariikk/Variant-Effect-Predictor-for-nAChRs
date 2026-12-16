"""Markdown report from results/final_eval_<ver>_all.jsonl (+ headline files of other versions + cleaning_transfer.json).
Every table carries macro-F1, micro-F1, accuracy, NNE-F1, LOF-F1, GOF-F1 and a paired p-value (project rule); extra metric tables follow.
python -X utf8 scripts/final_report.py plus8   ->  results/final_eval_plus8_report.md"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]; RES = ROOT / "results"
VER = sys.argv[1] if len(sys.argv) > 1 else "plus8"
CVN = {"random": "random 5-fold", "paper": "paper-grouped", "gene": "leave-one-subunit-out"}
def load(ver):
    p = RES / f"final_eval_{ver}_all.jsonl"; p = p if p.exists() else RES / f"final_eval_{ver}_headline.jsonl"
    R = {}
    for r in sorted((json.loads(l) for l in p.read_text().splitlines() if l.strip()), key=lambda r: r["seed"]):
        for a, m in r["arms"].items(): R.setdefault((a, r["cv"]), []).append(m)
    return R
R = load(VER); ARMS = list(dict.fromkeys(a for a, _ in R)); L = []
v = lambda a, cv, k: np.array([m[k] for m in R[(a, cv)]]) if k not in ("LOF", "NNE", "GOF") else np.array([m["f1"][{"LOF": 0, "NNE": 1, "GOF": 2}[k]] for m in R[(a, cv)]])
def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r, i in enumerate(o): run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1, run)
    return adj
def table(title, arms, ref, cv, one_sided=False, note=""):
    ref_v = v(ref, cv, "macro_f1") if ref else None; ps = {}
    for a in arms:
        if a != ref and ref and (a, cv) in R and (ref, cv) in R:
            x, r = v(a, cv, "macro_f1"), ref_v
            ps[a] = stats.ttest_rel(x, r, alternative="greater").pvalue if one_sided else stats.ttest_rel(x, r).pvalue
    hp = dict(zip(ps, holm(np.array(list(ps.values()))))) if ps else {}
    L.append(f"\n**{title} - {CVN[cv]}** (reference: {ref or 'none'}; p = paired t-test over seeds on macro-F1, {'one-sided greater' if one_sided else 'two-sided'}; Holm-adjusted in last column){note}\n")
    L.append("| arm | macro-F1 (sd) | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC | delta macro vs ref | p-value | p (Holm) |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for a in arms:
        if (a, cv) not in R: continue
        mf = v(a, cv, "macro_f1"); d = f"{mf.mean() - ref_v.mean():+.4f}" if ref and a != ref else ""
        L.append(f"| {a} | {mf.mean():.4f} ({mf.std(ddof=1):.3f}) | {v(a, cv, 'micro_f1').mean():.4f} | {v(a, cv, 'micro_f1').mean():.4f} | {v(a, cv, 'NNE').mean():.3f} | {v(a, cv, 'LOF').mean():.3f} | {v(a, cv, 'GOF').mean():.3f} | {v(a, cv, 'mcc').mean():.3f} | {d} | {f'{ps[a]:.4f}' if a in ps else ''} | {f'{hp[a]:.4f}' if a in hp else ''} |")
famof = {}
# family membership by naming convention (mirrors final_eval.py)
for a in ARMS:
    famof[a] = ("headline" if a in ("base82", "base82+seq", "full", "full+provenance") else "drop-one" if a.startswith("full - ") and a.split(" - ", 1)[1] not in ("seq block",) and "(" not in a else
                "drop-combined" if a.startswith("full - ") and "(" in a else "blocks" if a in ("full - seq block", "blocks only (no base features)", "provenance only") else
                "keep-only" if a.startswith("only ") else "cumulative" if a.startswith("cumulative") else "learner" if a.startswith("full [") else "species" if a.startswith("train ") else "other")
HEAD = ["base82", "base82+seq", "full", "full+provenance"]
L.append(f"# Final evaluation and ablation - {VER} ({int(R[('full', 'random')][0]['n']) if ('full', 'random') in R else '?'} rows, {len(R[('full', 'random')]) if ('full', 'random') in R else '?'} seeds)\n")
L.append("Model: ExtraTrees (500 trees, balanced_subsample, min_samples_leaf 2). Splits: random 5-fold; paper-grouped 5-fold (StratifiedGroupKFold on the paper/variant key); leave-one-subunit-out (split fixed, seeds vary the model). Every row is predicted once out-of-fold. "
         "p-values pair seeds on the same splits; row-bootstrap intervals are wider than seed variation suggests (see the CI table), so treat p < 0.05 as a hint, not proof.")
L.append("\n## 1. Headline (four arms, three CV protocols)")
for cv in CVN: table("Headline", HEAD, "base82", cv, one_sided=True)
L.append("\n## 2. All metrics for the headline arms (mean over seeds)\n")
L.append("| CV | arm | macro-F1 | micro-F1 | accuracy | weighted-F1 | balanced acc | MCC | kappa | ROC-AUC (OvR) | PR-AUC (OvR) | log-loss | LOF P / R | NNE P / R | GOF P / R |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for cv in CVN:
    for a in HEAD:
        g = lambda k: v(a, cv, k).mean(); pr = lambda i: f"{np.mean([m['prec'][i] for m in R[(a, cv)]]):.2f} / {np.mean([m['rec'][i] for m in R[(a, cv)]]):.2f}"
        L.append(f"| {CVN[cv]} | {a} | {g('macro_f1'):.4f} | {g('micro_f1'):.4f} | {g('micro_f1'):.4f} | {g('weighted_f1'):.4f} | {g('bal_acc'):.4f} | {g('mcc'):.4f} | {g('kappa'):.4f} | {g('roc_auc'):.4f} | {g('pr_auc'):.4f} | {g('logloss'):.3f} | {pr(0)} | {pr(1)} | {pr(2)} |")
# bootstrap CIs from seed-0 OOF predictions
rows = pd.read_csv(RES / f"{VER}_rows.csv"); yv = rows.effect.map({"LOF": 0, "No net effect": 1, "GOF": 2}).values
from sklearn.metrics import f1_score
L.append("\n## 3. Row-bootstrap 95% intervals (seed-0 out-of-fold predictions, 2000 resamples)\n\n| CV | arm | macro-F1 | 95% CI | micro-F1 | 95% CI |\n|---|---|---|---|---|---|")
rng = np.random.default_rng(0)
for cv in CVN:
    for a in HEAD:
        m0 = R[(a, cv)][0]
        if "oof_idx" not in m0: continue
        ix = np.array(m0["oof_idx"]); yp = np.array(m0["oof_pred"]); yt = yv[ix]; bs = []
        for _ in range(2000):
            b = rng.integers(0, len(ix), len(ix)); bs.append((f1_score(yt[b], yp[b], average="macro"), (yt[b] == yp[b]).mean()))
        bs = np.array(bs); lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        L.append(f"| {CVN[cv]} | {a} | {f1_score(yt, yp, average='macro'):.4f} | {lo[0]:.3f} - {hi[0]:.3f} | {(yt == yp).mean():.4f} | {lo[1]:.3f} - {hi[1]:.3f} |")
L.append("\n## 4. Ablation of feature groups (reference = full model, ExtraTrees)\nColumn groups of the 82 base features: physchem 24, substitution 3, position 1, subunit one-hot 16, species one-hot 3, conservation 3, structural 7, ESM-2 effect 2, ESM-2 PCs 16, GNM gating 3, allosteric 4. 'full' = 82 base + sequence-neighbour block + 3-D-neighbour block.")
for title, f in (("4a. Drop one group from full", "drop-one"), ("4b. Drop a combined group from full", "drop-combined"), ("4c. Neighbour / provenance blocks", "blocks"), ("4d. Keep only one group (no neighbour blocks)", "keep-only"), ("4e. Cumulative forward addition (no neighbour blocks)", "cumulative")):
    L.append(f"\n### {title}")
    arms = ["full"] + [a for a in ARMS if famof[a] == f] + (["base82+seq", "base82", "full+provenance"] if f == "blocks" else ["base82"] if f in ("keep-only", "cumulative") else [])
    for cv in CVN: table(title.split(". ", 1)[1], arms, "full", cv)
L.append("\n## 5. Learner comparison and baselines (same features and splits)")
for cv in CVN: table("Learners", ["full"] + [a for a in ARMS if famof[a] == "learner"], "full", cv)
L.append("\n## 6. Training-species ablation (test rows = human only)")
for cv in CVN:
    sa = [a for a in ARMS if famof[a] == "species"]
    if sa: table("Species", sa, "train all species -> test human", cv)
# data cleaning
L.append("\n## 7. Data-cleaning ablation (headline arms on each table version; test rows differ between versions)\n\n| version | CV | arm | rows | macro-F1 | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC |\n|---|---|---|---|---|---|---|---|---|---|---|")
NAME = {"plus5": "plus5 (original)", "plus7": "plus7 (+12 label fixes)", "plus7r": "plus7r (+12 fixes +15 relabels)", "plus7d": "plus7d (+12 fixes, 91 rows dropped)", "plus8": "plus8 (all cleaning)"}
for ver in NAME:
    try: RR = load(ver)
    except Exception: continue
    for cv in CVN:
        for a in ("full", "full+provenance"):
            if (a, cv) not in RR: continue
            g = lambda k: np.mean([m[k] for m in RR[(a, cv)]]); f = lambda i: np.mean([m["f1"][i] for m in RR[(a, cv)]])
            L.append(f"| {NAME[ver]} | {CVN[cv]} | {a} | {RR[(a, cv)][0]['n']} | {g('macro_f1'):.4f} | {g('micro_f1'):.4f} | {g('micro_f1'):.4f} | {f(1):.3f} | {f(0):.3f} | {f(2):.3f} | {g('mcc'):.3f} |")
ct = RES / "cleaning_transfer.json"
if ct.exists():
    d = json.load(open(ct)); L.append("\n## 8. Same test rows, different training labels (core test rows only; paired over seeds vs original plus5 labels)\n\n| CV | arm | training labels | test rows | macro-F1 (sd) | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | MCC | p-value (vs plus5) |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    for cv in CVN:
        for a in ("full", "full+provenance"):
            ref = np.array(d[f"{cv}|plus5 (original)|{a}"])
            for vv in ("plus5 (original)", "plus7 (12 corrections)", "plus8 (cleaned)"):
                x = np.array(d[f"{cv}|{vv}|{a}"]); p = "" if vv.startswith("plus5") else f"{stats.ttest_rel(x[:, 0], ref[:, 0], alternative='greater').pvalue:.4f}"
                L.append(f"| {CVN[cv]} | {a} | {vv} | {int(x[0, 6])} | {x[:, 0].mean():.4f} ({x[:, 0].std(ddof=1):.3f}) | {x[:, 1].mean():.4f} | {x[:, 1].mean():.4f} | {x[:, 3].mean():.3f} | {x[:, 2].mean():.3f} | {x[:, 4].mean():.3f} | {x[:, 5].mean():.3f} | {p} |")
L.append("\n## 9. Confusion matrices (mean over seeds, rows = true, columns = predicted; order LOF, NNE, GOF)\n")
for cv in CVN:
    for a in ("full", "full+provenance"):
        cm = np.mean([m["cm"] for m in R[(a, cv)]], axis=0).reshape(3, 3)
        L.append(f"**{CVN[cv]} - {a}**\n\n| true \\ pred | LOF | NNE | GOF |\n|---|---|---|---|\n" + "\n".join(f"| {n} | " + " | ".join(f"{cm[i, j]:.1f}" for j in range(3)) + " |" for i, n in enumerate(("LOF", "NNE", "GOF"))) + "\n")
out = RES / f"final_eval_{VER}_report.md"; out.write_text("\n".join(L), encoding="utf-8"); print("wrote", out, len(L), "lines")
