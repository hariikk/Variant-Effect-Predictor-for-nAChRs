"""Complex-level 3-D distance matrix between variants: in each real heteromeric structure (9DMG muscle, 6CNJ a4b2, 6PV7 a3b4, 7EKT a7 homopentamer) every chain is assigned to a gene by
sequence identity (>=80% with the gene's reference); a variant is placed on every chain copy of its gene; D[i,j] = min C-beta distance over all copy pairs. NaN if the two genes are not in the same complex
or a residue is unresolved.  Output: results/dcx_plus3.npy"""
import warnings; warnings.filterwarnings("ignore")
from exp_common_plus import *
from vep_nachr2.features import structural as S
df, X, y, is_new = load_plus("plus3"); genes = df.subunit.values; pos = df.position.values.astype(int)
COMPLEX = {"9DMG": ["CHRNA1", "CHRNB1", "CHRND", "CHRNE"], "6CNJ": ["CHRNA4", "CHRNB2"], "6PV7": ["CHRNA3", "CHRNB4"], "7EKT": ["CHRNA7"]}
n = len(df); D = np.full((n, n), np.nan); report = {}
for pdb, glist in COMPLEX.items():
    r = S._load_pdb_resources(pdb); model = r["structure"][0]; chains = [c.id for c in model]
    coords = {}  # (gene) -> list of dict pos->coord per chain
    for g in glist:
        ref = load_reference_sequence(g)
        for ch in chains:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore"); amap = S._build_alignment_map(ref, model[ch], ch)
            if not amap: continue
            d = {}
            for p, rid in amap.items():
                if rid in model[ch]:
                    res = model[ch][rid]; a = res["CB"] if "CB" in res else (res["CA"] if "CA" in res else None)
                    if a is not None: d[p] = a.coord
            if d: coords.setdefault(g, []).append((ch, d))
    report[pdb] = {g: [c for c, _ in v] for g, v in coords.items()}
    idx = [i for i in range(n) if genes[i] in glist]
    K = max(len(v) for v in coords.values())
    P = np.full((len(idx), K, 3), np.nan)
    for a_, i in enumerate(idx):
        for k, (ch, d) in enumerate(coords.get(genes[i], [])):
            if pos[i] in d: P[a_, k] = d[pos[i]]
    dd = np.full((K, K, len(idx), len(idx)), np.nan)
    for k in range(K):
        for l in range(K):
            dd[k, l] = np.linalg.norm(P[:, k][:, None] - P[:, l][None], axis=2)
    Dm = np.nanmin(dd.reshape(K * K, len(idx), len(idx)), 0)
    D[np.ix_(idx, idx)] = Dm
print(report); print("finite fraction among rows in complexes:", np.isfinite(D).sum() / max(1, sum(1 for g in genes) ** 2))
np.save(RESULTS_DIR / "dcx_plus3.npy", D)
for g in sorted(set(genes)): 
    i = np.where(genes == g)[0]; print(g, len(i), int(np.isfinite(D[i][:, i]).any(1).sum()), end=" | ")
