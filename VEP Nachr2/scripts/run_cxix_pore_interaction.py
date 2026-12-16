"""Idea 1: pore-lining (M2) position x change-in-chemistry features.  Prime numbering is taken from the alpha7 frame
(9' = alpha7 L270; 0' = 261) through the project's universal-position map.  python scripts/run_cxix_pore_interaction.py [n_seeds]"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from screen_arms import *
U = universal_pos(df); P = np.round(U - 261)
in_m2 = ((P >= -3) & (P <= 21)).astype(float)
PORE = np.array([-1, 2, 6, 9, 13, 16, 20])
face = np.isin(P, PORE).astype(float)
ring_dist = np.where(in_m2 > 0, np.min(np.abs(P[:, None] - PORE[None, :]), 1), 9.0)
prime = np.where(in_m2 > 0, P, 30.0)
helix_phase = np.where(in_m2 > 0, np.cos(np.deg2rad(100 * (P - 9))), 0.0)   # +1 on the 9' face of the helix
dh, dp, dv, dc = (X[:, COL[k]] for k in ("diff_hydrophobicity", "diff_polarity", "diff_volume", "diff_charge"))
wt_hyd, mt_hyd = X[:, COL["wt_hydrophobicity"]], X[:, COL["mt_hydrophobicity"]]
polar_gain = ((wt_hyd > 0.3) & (mt_hyd < wt_hyd - 0.3)).astype(float) if np.nanmax(np.abs(wt_hyd)) < 20 else (dh < 0).astype(float)
rsa = X[:, COL["rsa"]]
FLAGS = np.c_[in_m2, face, ring_dist, prime, helix_phase]
INTER = np.c_[face * dh, face * dp, face * dv, face * dc, face * polar_gain, in_m2 * dh, in_m2 * dv, in_m2 * polar_gain, helix_phase * dh, helix_phase * polar_gain]
BUR = np.c_[(1 - rsa) * dv, (1 - rsa) * dh, (1 - rsa) * dc, (1 - rsa) * dp, rsa * dv, rsa * dh]
key_prime = np.where(in_m2 > 0, P.astype(int).astype(str), "out")
key_prime_pg = np.char.add(key_prime, np.where(polar_gain > 0, "p", "n"))
ARMS = {"ref": {}, "+M2 flags": {"add": FLAGS}, "+M2 flags + interactions": {"add": np.hstack([FLAGS, INTER])},
        "+interactions only": {"add": INTER}, "+burial x chemistry": {"add": BUR},
        "+prime-position label rate": {"te": [key_prime]}, "+prime x polar-gain label rate": {"te": [key_prime_pg]},
        "+M2 flags + interactions + prime rate": {"add": np.hstack([FLAGS, INTER]), "te": [key_prime]},
        "+everything": {"add": np.hstack([FLAGS, INTER, BUR]), "te": [key_prime, key_prime_pg]}}
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    print("mean wt/mt hydrophobicity scale check:", float(np.nanmin(wt_hyd)), float(np.nanmax(wt_hyd)), "polar_gain rows:", int(polar_gain.sum()))
    run_arms(ARMS, list(range(n)), str(RESULTS_DIR / "pore_interaction_s0.json"))
