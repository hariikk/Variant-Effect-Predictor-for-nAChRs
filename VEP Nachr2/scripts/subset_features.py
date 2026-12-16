"""Features for a table version whose rows are a subset of (or identical to) a reference version: slice results/<ref>_X.npz and d3_<ref>.npy by row key and write results/<ver>_X.npz, d3_<ver>.npy, <ver>_rows.csv.
All feature groups are unsupervised or per-row (ESM-2 scores, PCA of residue embeddings, DSSP/SASA, conservation, GNM, one-hots), none uses labels, so slicing equals a rebuild up to the PCA basis (fit on the reference rows).
python -X utf8 scripts/subset_features.py plus8 plus5"""
import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import vep_nachr2.data.loader as L
from vep_nachr2.config import RESULTS_DIR
ver, ref = sys.argv[1], sys.argv[2]
ld = lambda v: L.dedupe_variants(L.load_mutation_data(data_file=f"{v}/final_mapped.xlsx"))[0].reset_index(drop=True)
df, rf = ld(ver), ld(ref)
k = lambda d: (d.species.astype(str) + "|" + d.subunit + "|" + d.position.astype(int).astype(str) + "|" + d.wildtype_aa + "|" + d.variant_aa)
assert not k(rf).duplicated().any() and not k(df).duplicated().any()
pos = {s: i for i, s in enumerate(k(rf))}; idx = np.array([pos[s] for s in k(df)])
X = np.load(RESULTS_DIR / f"{ref}_X.npz")["X"]; D = np.load(RESULTS_DIR / f"d3_{ref}.npy")
assert len(X) == len(rf) and D.shape[0] == len(rf)
np.savez_compressed(RESULTS_DIR / f"{ver}_X.npz", X=X[idx]); np.save(RESULTS_DIR / f"d3_{ver}.npy", D[np.ix_(idx, idx)]); df.to_csv(RESULTS_DIR / f"{ver}_rows.csv", index=False)
print(ver, "rows", len(df), "of ref", len(rf), "| X", X[idx].shape, "| labels", df.effect.value_counts().to_dict())
