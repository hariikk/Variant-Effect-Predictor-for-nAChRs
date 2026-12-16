"""Do assay / disease provenance columns (not biology) explain label differences?  Adds label-free columns: assay class (TEVC, patch/single-channel, binding/other),
disease annotation present.  These are reporting-habit proxies, NOT recommended deployment features - the run measures how much of the score they could buy.
python scripts/run_cxxix_provenance.py [n_seeds]"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from screen_arms import *
t = df.technique.astype(str).str.lower()
tevc = t.str.contains("tevc|two-electrode|oocyte|voltage-clamp").values
patch = t.str.contains("patch|single-channel|single channel|whole-cell").values
assay = np.c_[tevc & ~patch, patch & ~tevc, (~tevc) & (~patch), tevc & patch].astype(float)
clin = df.pathology.notna().values & ~df.pathology.astype(str).str.lower().isin(["nan", "none", ""]).values
ARMS = {"ref": {}, "+ assay class (4 columns)": {"add": assay}, "+ disease annotation present": {"add": clin[:, None].astype(float)}, "+ assay class + disease annotation": {"add": np.c_[assay, clin]}}
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    print("assay columns:", assay.sum(0), "disease-annotated rows:", int(clin.sum()))
    run_arms(ARMS, list(range(n)), str(RESULTS_DIR / "provenance_s0.json"))
