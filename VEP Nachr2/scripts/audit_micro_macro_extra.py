"""Extra checks after advisor review: (1) per-seed paired balanced-vs-unweighted for micro AND macro, (2) micro-macro decomposition per seed, (3) per-fold-averaged vs pooled macro-F1.
python -X utf8 scripts/audit_micro_macro_extra.py"""
import json, sys
from exp_common_plus import *
from scipy import stats
import pandas as pd
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="plus3/final_mapped.xlsx")); df = df.reset_index(drop=True); y = df.effect.map(LAB).values; N = len(y)
J = json.load(open(RESULTS_DIR / "audit_micro_macro.json")); B = np.array(J["balanced_subsample"]); U = np.array(J["no_class_weight"])
share = np.bincount(y) / N
def mm(yp): return f1_score(y, yp, average="micro"), f1_score(y, yp, average="macro")
mb = np.array([mm(p) for p in B]); mu = np.array([mm(p) for p in U])
print("| quantity | balanced_subsample | no class weight | paired diff (bal - unw) | paired t p (two-sided) | seeds bal>unw |\n|---|---:|---:|---:|---:|---:|")
for i, n in enumerate(["micro-F1 (=accuracy)", "macro-F1"]):
    d = mb[:, i] - mu[:, i]; t = stats.ttest_rel(mb[:, i], mu[:, i])
    print(f"| {n} | {mb[:,i].mean():.4f} | {mu[:,i].mean():.4f} | {d.mean():+.4f} (SD {d.std(ddof=1):.4f}) | {t.pvalue:.3f} | {(d>0).sum()}/10 |")
rows = []
for s, p in enumerate(B):
    R = np.array([np.mean(p[y == c] == c) for c in range(3)]); F = f1_score(y, p, average=None, labels=[0, 1, 2])
    t1 = float((share * (R - F)).sum()); t2 = float(((share - 1 / 3) * F).sum()); micro, macro = mm(p)
    rows.append((micro - macro, t1, t2))
r = np.array(rows); print(f"\ndecomposition per seed, mean (SD): micro-macro {r[:,0].mean():.4f} ({r[:,0].std(ddof=1):.4f}) = sum s_c(R_c-F1_c) {r[:,1].mean():.4f} ({r[:,1].std(ddof=1):.4f}) + sum (s_c-1/3)F1_c {r[:,2].mean():.4f} ({r[:,2].std(ddof=1):.4f})")
# pooled vs per-fold-averaged
pf = []
for s, p in enumerate(B):
    f = [f1_score(y[te], p[te], average="macro") for _, te in StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(N), y)]; pf.append((np.mean(f), mm(p)[1]))
pf = np.array(pf); print(f"macro-F1 per-fold-averaged {pf[:,0].mean():.4f} vs pooled {pf[:,1].mean():.4f} (diff {pf[:,0].mean()-pf[:,1].mean():+.4f})")
# kappa
kp = []
for p in B:
    po = np.mean(p == y); pe = float((np.bincount(p, minlength=3) / N * share).sum()); kp.append((po - pe) / (1 - pe))
print(f"Cohen kappa {np.mean(kp):.4f}; chance agreement pe {pe:.3f}")
