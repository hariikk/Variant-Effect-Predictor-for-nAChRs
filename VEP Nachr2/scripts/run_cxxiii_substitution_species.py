"""Do explicit amino-acid identity features or the species flag matter?  Arms add only label-free columns (no target encoding), so no leak
is possible.  python scripts/run_cxxiii_substitution_species.py [n_seeds]"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from screen_arms import *
AA = "ACDEFGHIKLMNPQRSTVWY"; wt = df.wildtype_aa.values; mt = df.variant_aa.values
WT = np.array([[a == b for b in AA] for a in wt], float); MT = np.array([[a == b for b in AA] for a in mt], float)
CL = {**{a: 0 for a in "AVLIM"}, **{a: 1 for a in "FWY"}, **{a: 2 for a in "STNQ"}, **{a: 3 for a in "KRH"}, **{a: 4 for a in "DE"}, "G": 5, "P": 6, "C": 7}
CP = np.eye(64)[[CL[a] * 8 + CL[b] for a, b in zip(wt, mt)]]; CP = CP[:, CP.sum(0) > 0]
chg = {"D": -1, "E": -1, "K": 1, "R": 1}
FL = np.array([[b == "P", a == "P", b == "G", a == "G", b == "C", a == "C", chg.get(a, 0) * chg.get(b, 0) < 0, (chg.get(a, 0) == 0) & (chg.get(b, 0) != 0), (chg.get(a, 0) != 0) & (chg.get(b, 0) == 0)] for a, b in zip(wt, mt)], float)
SP = [COL["species_human"], COL["species_mouse"], COL["species_rat"]]
ARMS = {"ref": {}, "species flag removed": {"drop": SP}, "+ wild-type one-hot (20)": {"add": WT}, "+ mutant one-hot (20)": {"add": MT},
        "+ both one-hots (40)": {"add": np.hstack([WT, MT])}, "+ class-pair one-hot + 9 swap flags": {"add": np.hstack([CP, FL])}, "+ all of these": {"add": np.hstack([WT, MT, CP, FL])}}
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    run_arms(ARMS, list(range(n)), str(RESULTS_DIR / "subst_species_s0.json"))
