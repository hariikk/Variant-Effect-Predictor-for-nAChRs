"""Build training-only pseudo-NNE rows from gnomAD r4 common missense variants and their 82-feature matrices (cached)."""
import sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from exp_common_plus import *
from run_family_and_go import full_features
df, X, y, is_new = load_plus()
g = pd.read_csv(ROOT / "data/raw/gnomad/gnomad_r4_missense.csv"); g = g[g.wt_match & (g.af >= 1e-5)].copy()
have = set(zip(df.subunit, df.position.astype(int), df.wildtype_aa, df.variant_aa))
g = g[[ (a, int(b), c, d) not in have for a, b, c, d in zip(g.gene, g.pos, g.wt, g.mt)]].reset_index(drop=True)
print("gnomAD rows AF>=1e-5 not in dataset:", len(g), "| AF>=1e-4:", int((g.af >= 1e-4).sum()))
t = df.iloc[np.zeros(len(g), int)].copy().reset_index(drop=True)
t["species"] = "human"; t["subunit"] = g.gene.values; t["position"] = g.pos.values; t["wildtype_aa"] = g.wt.values; t["variant_aa"] = g.mt.values
t["effect"] = "No net effect"; t["technique"] = np.nan; t["pathology"] = np.nan; t["pmid"] = "gnomAD"; t["doi"] = np.nan; t["entry_by"] = "gnomad"; t["original_position"] = g.pos.values; t["mapping_status"] = "precursor"
Xg = full_features(t)
np.savez(RESULTS_DIR / "gnomad_aug.npz", X=Xg, af=g.af.values, gene=g.gene.values, pos=g.pos.values, wt=g.wt.values, mt=g.mt.values)
print("features", Xg.shape, "nan", int(np.isnan(Xg).sum()))
