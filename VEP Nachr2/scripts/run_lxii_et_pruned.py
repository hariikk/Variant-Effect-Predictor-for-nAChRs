"""Run LXII: pruned feature sets with fixed ExtraTrees (paper / standard / subunit CV; seeds 0-9 and fresh 10-19)."""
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
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="final_mapped.xlsx")); df = df.reset_index(drop=True)
X0 = np.load(ROOT / "results" / "paper_cv" / "features.npz")["X_dd"]; y = df.effect.map({"LOF": 0, "No net effect": 1, "GOF": 2}).values
G = {"paper": L.make_paper_group_key(df), "subunit": L.make_subunit_group_key(df)}
GR = {"physicochemical": (0, 24), "substitution": (24, 27), "positional": (27, 47), "conservation": (47, 50), "structural_core": (50, 57),
      "esm2": (57, 59), "esm_embeddings": (59, 75), "gating": (75, 78), "allosteric_interaction": (78, 82)}
def keep(groups): return np.concatenate([np.arange(*GR[g]) for g in groups])
sets = {"all 82": np.arange(82),
        "drop cons+struct": keep([g for g in GR if g not in ("conservation", "structural_core")]),
        "drop cons+struct+allo": keep([g for g in GR if g not in ("conservation", "structural_core", "allosteric_interaction")]),
        "drop cons+struct+physico": keep([g for g in GR if g not in ("conservation", "structural_core", "physicochemical")]),
        "core: positional+subst+esm_emb+esm2+gating": keep(["positional", "substitution", "esm_embeddings", "esm2", "gating"])}
mk = lambda s: ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=3, n_jobs=6, random_state=s)
out = {}
for seeds, tag in ((range(0, 10), "s0-9"), (range(10, 20), "s10-19")):
    for mode in ("paper", "standard", "subunit"):
        base = None
        for nm, cols in sets.items():
            r = []
            for s in seeds:
                sp = StratifiedKFold(5, shuffle=True, random_state=s).split(X0, y) if mode == "standard" else StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X0, y, G[mode])
                yt, yp = [], []
                for tr, te in sp: yt += list(y[te]); yp += list(mk(s).fit(X0[tr][:, cols], y[tr]).predict(X0[te][:, cols]))
                r.append((f1_score(yt, yp, average="macro"), f1_score(yt, yp, average="micro")))
            r = np.array(r); out[f"{tag}|{mode}|{nm}"] = r.tolist(); base = r if base is None else base
            p = paired_greater(r[:, 0], base[:, 0])[1] if nm != "all 82" else float("nan")
            print(f"{tag:7s} {mode:8s} {nm:44s} n_feat {len(cols):3d} macro {r[:,0].mean():.4f} micro {r[:,1].mean():.4f} d {r[:,0].mean()-base[:,0].mean():+.4f} p {p:.3f}", flush=True)
(ROOT / "results" / "et_pruned.json").write_text(json.dumps(out))
