"""Idea 4: do the 'pure' amino-acid swaps survive when same-paper rows are hidden?  For every row, predict the majority label
of the SAME swap among rows from OTHER papers (no shared PMID); compare with a permutation null (labels shuffled within
gene x species).  python scripts/run_cxxi_swap_cross_paper.py"""
import sys, json; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from exp_common_plus import *
import pandas as pd
df, X, y, _ = load_plus("plus3")
pm = [set(str(p).replace(";", ",").split(",")) - {"", "nan"} for p in df.pmid]
pm = [{x.strip() for x in s} for s in pm]
AA_CL = {**{a: "aliph" for a in "AVLIM"}, **{a: "arom" for a in "FWY"}, **{a: "polar" for a in "STNQ"}, **{a: "pos" for a in "KRH"}, **{a: "neg" for a in "DE"}, "G": "G", "P": "P", "C": "C"}
swap = np.array([a + ">" + b for a, b in zip(df.wildtype_aa, df.variant_aa)]); cpair = np.array([AA_CL[a] + ">" + AA_CL[b] for a, b in zip(df.wildtype_aa, df.variant_aa)])
other = np.array([[not (pm[i] & pm[j]) for j in range(len(df))] for i in range(len(df))])
strata = (df.species + "|" + df.subunit).values
def cross_paper_acc(yv, key, min_other=3):
    ok = []; hit = []
    for i in range(len(yv)):
        m = (key == key[i]) & other[i]; m[i] = False
        if m.sum() >= min_other:
            ok.append(i); hit.append(np.bincount(yv[m], minlength=3).argmax() == yv[i])
    return np.array(ok), np.array(hit)
rng = np.random.default_rng(0)
def perm():
    yp = y.copy()
    for s in np.unique(strata):
        i = np.where(strata == s)[0]; yp[i] = rng.permutation(y[i])
    return yp
res = {}
print("| grouping | rows scored (>=3 other-paper rows of the same group) | cross-paper accuracy | permutation null mean (95% upper) | p (perm) |\n|---|---|---|---|---|")
for name, key in [("exact swap", swap), ("class pair", cpair)]:
    ok, hit = cross_paper_acc(y, key); obs = hit.mean()
    nulls = np.array([cross_paper_acc(perm(), key)[1].mean() for _ in range(100)])
    p = (np.sum(nulls >= obs) + 1) / (len(nulls) + 1); res[name] = dict(n=int(len(ok)), acc=float(obs), null=float(nulls.mean()), p=float(p))
    print(f"| {name} | {len(ok)} | {obs:.3f} | {nulls.mean():.3f} ({np.percentile(nulls,97.5):.3f}) | {p:.3f} |")
print("\nThe headline 'pure' swaps, shown per paper:\n\n| swap | rows | papers | majority label | share | share after dropping each single paper (min over papers) |\n|---|---|---|---|---|---|")
names = ["LOF", "NNE", "GOF"]
for sw in ["Y>C", "V>S", "L>S", "E>A", "E>K"]:
    m = swap == sw; yy = y[m]; maj = np.bincount(yy, minlength=3).argmax(); papers = set().union(*[pm[i] for i in np.where(m)[0]])
    mins = []
    for pp in papers:
        keep = np.array([pp not in pm[i] for i in np.where(m)[0]])
        if keep.sum() >= 3: mins.append((yy[keep] == maj).mean())
    print(f"| {sw} | {m.sum()} | {len(papers)} | {names[maj]} | {(yy==maj).mean():.2f} | {min(mins) if mins else float('nan'):.2f} |")
    res[sw] = dict(n=int(m.sum()), papers=len(papers), major=names[maj], share=float((yy == maj).mean()), min_drop=float(min(mins)) if mins else None)
json.dump(res, open(RESULTS_DIR / "swap_cross_paper.json", "w"), indent=1)
