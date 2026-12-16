"""Hand-calculation tables from results/metric_breakdown_<ver>.json. python -X utf8 scripts/metric_breakdown_report.py plus3"""
import sys, json, numpy as np
from scipy import stats
ver = sys.argv[1] if len(sys.argv) > 1 else "plus3"
d = json.load(open(f"results/metric_breakdown_{ver}.json"))
C = ["LOF", "NNE", "GOF"]
def hand(cm):
    cm = np.array(cm, float); N = cm.sum(); tp = np.diag(cm); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp; sup = cm.sum(1)
    P = tp / (tp + fp); R = tp / (tp + fn); F = 2 * P * R / (P + R)
    micro_P = tp.sum() / (tp.sum() + fp.sum()); micro_R = tp.sum() / (tp.sum() + fn.sum()); micro = 2 * micro_P * micro_R / (micro_P + micro_R)
    return dict(cm=cm, N=N, tp=tp, fp=fp, fn=fn, sup=sup, P=P, R=R, F=F, macro=F.mean(), weighted=(sup / N * F).sum(), micro=micro, micro_P=micro_P, micro_R=micro_R, acc=tp.sum() / N)
for key in ("full|random", "full|paper"):
    r = d[key][0]; h = hand(r["cm"])
    print(f"\n=== worked example: {key}, seed 0 ===")
    print("confusion matrix (rows = true, cols = predicted)\n| true \\ pred | LOF | NNE | GOF | row total (support) |\n|---|---|---|---|---|")
    for i, c in enumerate(C): print(f"| {c} | " + " | ".join(f"{int(h['cm'][i,j])}" for j in range(3)) + f" | {int(h['sup'][i])} |")
    print(f"| col total | " + " | ".join(f"{int(h['cm'][:,j].sum())}" for j in range(3)) + f" | {int(h['N'])} |")
    print("\n| class | support | TP | FP | FN | precision = TP/(TP+FP) | recall = TP/(TP+FN) | F1 = 2PR/(P+R) | share = support/N |\n|---|---|---|---|---|---|---|---|---|")
    for i, c in enumerate(C): print(f"| {c} | {int(h['sup'][i])} | {int(h['tp'][i])} | {int(h['fp'][i])} | {int(h['fn'][i])} | {h['P'][i]:.4f} | {h['R'][i]:.4f} | {h['F'][i]:.4f} | {h['sup'][i]/h['N']:.4f} |")
    print(f"\nsum TP {int(h['tp'].sum())}, sum FP {int(h['fp'].sum())}, sum FN {int(h['fn'].sum())}, N {int(h['N'])}")
    print(f"micro P = {int(h['tp'].sum())}/({int(h['tp'].sum())}+{int(h['fp'].sum())}) = {h['micro_P']:.4f}; micro R = {int(h['tp'].sum())}/({int(h['tp'].sum())}+{int(h['fn'].sum())}) = {h['micro_R']:.4f}; micro-F1 = {h['micro']:.4f}; accuracy = {h['acc']:.4f}")
    print("macro-F1 = (" + " + ".join(f"{x:.4f}" for x in h['F']) + f")/3 = {h['macro']:.4f}")
    print("weighted-F1 = " + " + ".join(f"{s/h['N']:.4f}x{x:.4f}" for s, x in zip(h['sup'], h['F'])) + f" = {h['weighted']:.4f}")
    print(f"sklearn check: macro {r['macro']:.4f} micro {r['micro']:.4f} weighted {r['weighted']:.4f}")
print("\n=== 10-seed mean per class (full model) ===")
for key in ("full|random", "full|paper", "full|gene"):
    hs = [hand(r["cm"]) for r in d[key]]
    print(f"\n{key}\n| class | support | TP | FP | FN | precision | recall | F1 |\n|---|---|---|---|---|---|---|---|")
    for i, c in enumerate(C): print(f"| {c} | {hs[0]['sup'][i]:.0f} | {np.mean([h['tp'][i] for h in hs]):.1f} | {np.mean([h['fp'][i] for h in hs]):.1f} | {np.mean([h['fn'][i] for h in hs]):.1f} | {np.mean([h['P'][i] for h in hs]):.3f} | {np.mean([h['R'][i] for h in hs]):.3f} | {np.mean([h['F'][i] for h in hs]):.3f} |")
    print(f"macro {np.mean([h['macro'] for h in hs]):.4f} | micro {np.mean([h['micro'] for h in hs]):.4f} | weighted {np.mean([h['weighted'] for h in hs]):.4f}")
NAME = {"base82": "82 base", "base82+seq": "+ seq block", "full": "full (+ 3-D block)", "full+provenance": "full + provenance"}
CVN = {"random": "random 5-fold", "paper": "paper-grouped", "gene": "leave-one-subunit-out"}
print("\n=== variation table (10-seed means; p = paired one-sided on macro-F1 vs 82 base of the same CV) ===")
print("| CV | arm | macro-F1 | micro-F1 | accuracy | weighted-F1 | NNE-F1 | LOF-F1 | GOF-F1 | weighted - macro | micro - macro | p-value |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
for cv in CVN:
    ref = np.array([r["macro"] for r in d[f"base82|{cv}"]])
    for a in NAME:
        rs = d[f"{a}|{cv}"]; ma = np.array([r["macro"] for r in rs]); mi = np.mean([r["micro"] for r in rs]); w = np.mean([r["weighted"] for r in rs]); f = np.mean([r["f1"] for r in rs], 0)
        p = "" if a == "base82" else f"{stats.ttest_rel(ma, ref, alternative='greater').pvalue:.3f}"
        print(f"| {CVN[cv]} | {NAME[a]} | {ma.mean():.4f} | {mi:.4f} | {mi:.4f} | {w:.4f} | {f[1]:.3f} | {f[0]:.3f} | {f[2]:.3f} | {w-ma.mean():+.4f} | {mi-ma.mean():+.4f} | {p} |")
print("\nclass shares of the table: " + ", ".join(f"{c} {s:.3f}" for c, s in zip(C, np.array(d['full|random'][0]['cm']).sum(1) / np.array(d['full|random'][0]['cm']).sum())))
