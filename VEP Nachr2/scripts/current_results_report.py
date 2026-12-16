"""Markdown tables from results/current_results_<ver>.json. Paired one-sided t-test over seeds on macro-F1 vs the stated reference arm.
python -X utf8 scripts/current_results_report.py plus3"""
import sys, json, numpy as np
from scipy import stats
ver = sys.argv[1] if len(sys.argv) > 1 else "plus3"
d = json.load(open(f"results/current_results_{ver}.json"))
NAME = {"base82": "82 base features", "base82+seq": "+ sequence-neighbour block (Run 54)", "full": "+ 3-D neighbour block (Run 66) = full model", "full+provenance": "full + provenance columns (Run 67)"}
CVN = {"random": "random 5-fold", "paper": "paper-grouped", "gene": "leave-one-subunit-out"}
print("| CV | arm | macro-F1 | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | p-value (vs 82 base) |\n|---|---|---|---|---|---|---|---|---|")
for cv in ("random", "paper", "gene"):
    ref = np.array(d[f"base82|{cv}"])
    for arm in NAME:
        v = np.array(d[f"{arm}|{cv}"]); p = ""
        if arm != "base82": p = f"{stats.ttest_rel(v[:,0], ref[:,0], alternative='greater').pvalue:.3f}"
        sd = v[:,0].std(ddof=1)
        print(f"| {CVN[cv]} | {NAME[arm]} | {v[:,0].mean():.4f} (sd {sd:.3f}) | {v[:,1].mean():.4f} | {v[:,1].mean():.4f} | {v[:,3].mean():.3f} | {v[:,2].mean():.3f} | {v[:,4].mean():.3f} | {p} |")
print("\nprovenance vs full (paired, one-sided, macro):")
for cv in CVN:
    a = np.array(d[f"full+provenance|{cv}"])[:,0]; b = np.array(d[f"full|{cv}"])[:,0]
    print(cv, f"{a.mean()-b.mean():+.4f}", f"p={stats.ttest_rel(a,b,alternative='greater').pvalue:.4f}", f"seeds better {int((a>b).sum())}/{len(a)}")
print("\nfull vs base82 (paired two-sided, macro):")
for cv in CVN:
    a = np.array(d[f"full|{cv}"])[:,0]; b = np.array(d[f"base82|{cv}"])[:,0]
    print(cv, f"{a.mean()-b.mean():+.4f}", f"two-sided p={stats.ttest_rel(a,b).pvalue:.4f}")
