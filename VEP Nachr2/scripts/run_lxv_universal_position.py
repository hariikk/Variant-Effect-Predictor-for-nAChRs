"""Run LXV: universal (CHRNA7-frame) position coordinate as an extra feature for fixed ExtraTrees (paper / standard / subunit CV, seeds 0-9 and 10-19).
Every gene's residue is mapped through the Compara paralogue alignment to the CHRNA7 reference; gaps are filled by linear interpolation along the gene."""
import sys, json, warnings
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import vep_nachr2.data.loader as L
from vep_nachr2.stats import paired_greater
from vep_nachr2.features.homolog_map import build_pos_maps
from vep_nachr2.data.reference import load_reference_sequence
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="final_mapped.xlsx")); df = df.reset_index(drop=True)
X0 = np.load(ROOT / "results" / "paper_cv" / "features.npz")["X_dd"]; y = df.effect.map({"LOF": 0, "No net effect": 1, "GOF": 2}).values
G = {"paper": L.make_paper_group_key(df), "subunit": L.make_subunit_group_key(df)}
pm = build_pos_maps(); U = {}
for g in sorted(set(df.subunit)):
    n = len(load_reference_sequence(g)); u = np.full(n + 1, np.nan)
    if g == "CHRNA7": u[1:] = np.arange(1, n + 1)
    else:
        m = pm[(g, "CHRNA7")]; u[m > 0] = m[m > 0]
        idx = np.where(~np.isnan(u))[0]; u[1:] = np.interp(np.arange(1, n + 1), idx, u[idx]) if len(idx) > 1 else np.arange(1, n + 1)
    U[g] = u
pos = np.array([U[g][int(p)] for g, p in zip(df.subunit, df.position)])
print("universal pos range", np.nanmin(pos), np.nanmax(pos), "nan", np.isnan(pos).sum())
cols72 = np.r_[0:47, 57:82]
arms = {"82 base": X0, "82 + upos": np.c_[X0, pos], "72 base": X0[:, cols72], "72 + upos": np.c_[X0[:, cols72], pos],
        "72 + upos + upos_bin(5)": np.c_[X0[:, cols72], pos, np.round(pos / 5)]}
mk = lambda s: ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=3, n_jobs=6, random_state=s)
out = {}
for mode in ("paper", "standard", "subunit"):
    for seeds, tag in ((range(0, 10), "s0-9"), (range(10, 20), "s10-19")):
        bases = {}
        for nm, X in arms.items():
            r = []
            for s in seeds:
                sp = StratifiedKFold(5, shuffle=True, random_state=s).split(X, y) if mode == "standard" else StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, G[mode])
                yt, yp = [], []
                for tr, te in sp: yt += list(y[te]); yp += list(mk(s).fit(X[tr], y[tr]).predict(X[te]))
                r.append((f1_score(yt, yp, average="macro"), f1_score(yt, yp, average="micro")))
            r = np.array(r); out[f"{mode}|{tag}|{nm}"] = r.tolist()
            ref = nm.replace(" + upos_bin(5)", "").replace(" + upos", " base").replace("72 base base", "72 base")
            b = {"82 + upos": "82 base", "72 + upos": "72 base", "72 + upos + upos_bin(5)": "72 base"}.get(nm)
            p = paired_greater(r[:, 0], np.array(out[f"{mode}|{tag}|{b}"])[:, 0])[1] if b else float("nan")
            d = r[:, 0].mean() - np.array(out[f"{mode}|{tag}|{b}"])[:, 0].mean() if b else 0
            print(f"{mode:8s} {tag:7s} {nm:26s} macro {r[:,0].mean():.4f} micro {r[:,1].mean():.4f} d {d:+.4f} p {p:.3f}", flush=True)
(ROOT / "results" / "universal_position.json").write_text(json.dumps(out))
