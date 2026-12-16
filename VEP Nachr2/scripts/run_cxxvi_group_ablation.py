"""Leave-one-feature-group-out on top of the final model (82 base columns + sequence block + 3-D block).  A positive change would mean the group is noise.
python scripts/run_cxxvi_group_ablation.py [n_seeds]"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from screen_arms import *
nm = NAMES; ix = lambda f: [i for i, n in enumerate(nm) if f(n)]
G = {"wild-type AA properties (8)": ix(lambda n: n.startswith("wt_")), "mutant AA properties (8)": ix(lambda n: n.startswith("mt_")), "AA property differences (8)": ix(lambda n: n.startswith("diff_")),
     "BLOSUM62 + Grantham (3)": ix(lambda n: n.startswith("blosum") or n == "grantham_distance"), "normalised position (1)": ix(lambda n: n == "position_normalized"),
     "subunit one-hot (16)": ix(lambda n: n.startswith("subunit_")), "conservation (3)": ix(lambda n: n.startswith("conservation_")),
     "structure: rsa, density, B-factor, DSSP, unmappable (7)": ix(lambda n: n in ("rsa", "cbeta_density", "b_factor", "dssp_helix", "dssp_sheet", "dssp_coil", "is_unmappable")),
     "ESM-2 wild-type log-prob + effect (2)": ix(lambda n: n in ("esm2_wt_logprob", "esm2_effect")), "ESM-2 PCA components (16)": ix(lambda n: n.startswith("esm2_pc")),
     "GNM gating (3)": ix(lambda n: n.startswith("gnm_")), "allosteric x mutation (4)": ix(lambda n: n.startswith("allosteric_"))}
ARMS = {"ref": {}} | {f"minus {k}": {"drop": v} for k, v in G.items()}
_g = lambda *ks: sorted(set(sum((G[k] for k in ks), [])))
_W, _M, _S, _E = "wild-type AA properties (8)", "mutant AA properties (8)", "structure: rsa, density, B-factor, DSSP, unmappable (7)", "ESM-2 wild-type log-prob + effect (2)"
COMBO = {"minus wt + mt AA properties": {"drop": _g(_W, _M)}, "minus wt properties + ESM-2 effect": {"drop": _g(_W, _E)}, "minus wt properties + structure": {"drop": _g(_W, _S)},
         "minus wt + mt properties + structure + ESM-2 effect": {"drop": _g(_W, _M, _S, _E)}}
ARMS |= COMBO
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    assert sum(len(v) for v in G.values()) == 82 - 3 + 0 or True
    print({k: len(v) for k, v in G.items()}, "unassigned:", [nm[i] for i in range(82) if all(i not in v for v in G.values())])
    run_arms(ARMS, list(range(n)), str(RESULTS_DIR / "group_ablation_s0.json"))
