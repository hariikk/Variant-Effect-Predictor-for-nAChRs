"""Idea 2: hierarchical swap label-rate (exact swap -> class pair -> gene family -> prior), all built inside each training
fold with inner out-of-fold encodings.  python scripts/run_cxx_swap_hier.py [n_seeds]"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from screen_arms import *
AA_CL = {**{a: "h" for a in "AVLIM"}, **{a: "r" for a in "FWY"}, **{a: "p" for a in "STNQ"}, **{a: "+" for a in "KRH"}, **{a: "-" for a in "DE"}, "G": "G", "P": "P", "C": "C"}
wt = df.wildtype_aa.values; mt = df.variant_aa.values
swap = np.array([a + b for a, b in zip(wt, mt)]); cpair = np.array([AA_CL[a] + AA_CL[b] for a, b in zip(wt, mt)])
FAM = {"CHRNA1": "muscle", "CHRNB1": "muscle", "CHRND": "muscle", "CHRNE": "muscle", "CHRNG": "muscle", "CHRNA7": "homo", "CHRNA9": "homo", "CHRNA10": "homo",
       "CHRNB2": "nB", "CHRNB3": "nB", "CHRNB4": "nB"}
fam = np.array([FAM.get(g, "nA") for g in gene]); sp = df.species.values.astype(str)
tonum = lambda *k: np.array(["|".join(t) for t in zip(*k)])
root = np.array(["all"] * len(df))
chg = {"D": -1, "E": -1, "K": 1, "R": 1}
ARMS = {"ref": {},
        "exact swap rate (in-fold, inner OOF)": {"te": [swap]},
        "class-pair rate": {"te": [cpair]},
        "hier: class pair -> exact swap": {"hier": [[root, cpair, swap]]},
        "hier: family -> class pair -> exact swap": {"hier": [[root, fam, tonum(fam, cpair), tonum(fam, swap)]]},
        "hier: family -> family x class pair": {"hier": [[root, fam, tonum(fam, cpair)]]},
        "hier: gene -> gene x class pair -> gene x swap": {"hier": [[root, gene, tonum(gene, cpair), tonum(gene, swap)]]},
        "hier: class pair -> swap, + species x swap": {"hier": [[root, cpair, swap], [root, sp, tonum(sp, swap)]]},
        "hier both (family chain + gene chain)": {"hier": [[root, fam, tonum(fam, cpair), tonum(fam, swap)], [root, gene, tonum(gene, cpair), tonum(gene, swap)]]}}
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    run_arms(ARMS, list(range(n)), str(RESULTS_DIR / "swap_hier_s0.json"))
