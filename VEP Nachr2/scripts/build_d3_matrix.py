"""Build within-subunit 3D (C-beta; CA for Gly) distance matrix between all v3-table variants, using each gene's own structure
(PDB_MAPPING chain). Rows in different genes, or unmapped positions, get NaN. Output: results/d3_plus3.npy"""
import sys, warnings; warnings.filterwarnings("ignore")
from exp_common_plus import *
from vep_nachr2.config import PDB_MAPPING
from vep_nachr2.features import structural as S
df, X, y, is_new = load_plus("plus3")
res = {}; D = np.full((len(df), len(df)), np.nan); cov = {}
for g in sorted(set(df.subunit)):
    info = PDB_MAPPING[g]; r = S._load_pdb_resources(info["pdb_id"]); chain = r["structure"][0][info["chain"]]
    amap = S._build_alignment_map(load_reference_sequence(g), chain, info["chain"])
    idx = np.where(df.subunit.values == g)[0]; pts = {}
    for i in idx:
        rid = amap.get(int(df.position.iloc[i]))
        if rid is None or rid not in chain: continue
        res_ = chain[rid]; a = res_["CB"] if "CB" in res_ else (res_["CA"] if "CA" in res_ else None)
        if a is not None: pts[i] = a.coord
    cov[g] = (len(pts), len(idx))
    ii = np.array(sorted(pts)); 
    if len(ii) == 0: continue
    C = np.stack([pts[i] for i in ii]); d = np.linalg.norm(C[:, None] - C[None], axis=2); D[np.ix_(ii, ii)] = d
print({g: f"{a}/{b}" for g, (a, b) in cov.items()})
np.save(RESULTS_DIR / "d3_plus3.npy", D); print("saved", D.shape, "finite frac within-gene:", np.isfinite(D).sum() / sum(b * b for _, b in cov.values()))
