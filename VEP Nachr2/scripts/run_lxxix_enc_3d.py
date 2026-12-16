"""Run LXXIX: 3-D neighbourhood target encoding. For each variant, class mass of TRAINING variants of the same gene whose C-alpha is within 8 / 12 A of the query's C-alpha (gene's own cryo-EM/AlphaFold chain),
and the 3-D distance to the nearest training variant of each class. Combined with the sequence encoding (hard5 + nearest). Standard 5-fold CV, plus 910, 10 seeds.   python scripts/run_lxxix_enc_3d.py"""
import json, warnings
from joblib import Parallel, delayed
from exp_common_plus import *
from vep_nachr2.config import PDB_MAPPING
from vep_nachr2.features.structural import load_all_pdb_resources, _build_alignment_map
df, X, y, is_new = load_plus(); gene = df.subunit.values; pos = df.position.values.astype(int); n = len(df)
res = load_all_pdb_resources(); CA = {}
for g in sorted(set(gene)):
    info = PDB_MAPPING[g]; r = res.get(info["pdb_id"]); CA[g] = {}
    if not r: continue
    chain = r["structure"][0][info["chain"]]; amap = _build_alignment_map(load_reference_sequence(g), chain, info["chain"])
    for p, rid in amap.items():
        try: CA[g][p] = np.array(chain[rid]["CA"].coord)
        except Exception: pass
    print(g, "mapped residues with CA:", len(CA[g]), flush=True)
xyz = np.full((n, 3), np.nan)
for i in range(n):
    c = CA[gene[i]].get(pos[i]); 
    if c is not None: xyz[i] = c
print("rows with coordinates:", int((~np.isnan(xyz[:, 0])).sum()), "of", n)
D3 = np.full((n, n), np.inf)
for g in set(gene):
    ii = np.where((gene == g) & ~np.isnan(xyz[:, 0]))[0]
    if len(ii): D3[np.ix_(ii, ii)] = np.linalg.norm(xyz[ii][:, None] - xyz[ii][None, :], axis=2)
P = np.abs(pos[:, None] - pos[None, :]).astype(float); SG = gene[:, None] == gene[None, :]
def seqenc(qi, ti, loo, alpha=3.0):
    prior = np.bincount(y[ti], minlength=3) / len(ti); Y = np.stack([(y[ti] == c) for c in range(3)], 0)
    S = SG[np.ix_(qi, ti)] & (qi[:, None] != ti[None, :]) if loo else SG[np.ix_(qi, ti)]
    d = P[np.ix_(qi, ti)]; D = S & (d <= 5); cnt = np.stack([(D & Y[c][None, :]).sum(1) for c in range(3)], 1).astype(float); nn = cnt.sum(1, keepdims=True)
    out = [(cnt + alpha * prior) / (nn + alpha), np.log1p(nn)]
    for c in range(3): out.append(np.minimum(np.where(S & Y[c][None, :], d, np.inf).min(1), 50)[:, None])
    return np.hstack(out)
def encenc(qi, ti, loo, rad, alpha=3.0, near=True):
    prior = np.bincount(y[ti], minlength=3) / len(ti); Y = np.stack([(y[ti] == c) for c in range(3)], 0)
    d = D3[np.ix_(qi, ti)].copy()
    if loo: d[qi[:, None] == ti[None, :]] = np.inf
    out = []
    for r in rad:
        D = d <= r; cnt = np.stack([(D & Y[c][None, :]).sum(1) for c in range(3)], 1).astype(float); nn = cnt.sum(1, keepdims=True); out += [(cnt + alpha * prior) / (nn + alpha), np.log1p(nn)]
    if near:
        for c in range(3): out.append(np.minimum(np.where(Y[c][None, :], d, np.inf).min(1), 40)[:, None])
    return np.hstack(out)
def mk(seq, td, rad=(8, 12), near=True):
    def f(a, b):
        A, B = [X[a]], [X[b]]
        if seq: A.append(seqenc(a, a, True)); B.append(seqenc(b, a, False))
        if td: A.append(encenc(a, a, True, rad, near=near)); B.append(encenc(b, a, False, rad, near=near))
        return np.hstack(A), np.hstack(B)
    return f
ARMS = {"base": None, "seq hard5+nearest": mk(True, False), "3D r8,r12+nearest": mk(False, True), "3D r8 only": mk(False, True, (8,), False), "seq + 3D": mk(True, True), "seq + 3D r8": mk(True, True, (8,), False)}
out = {}
for mn in ("ET", "RF", "CB"):
    for nm, fn in ARMS.items():
        out[f"{mn}|{nm}"] = Parallel(n_jobs=10)(delayed(cv_seed)(mn, X, y, s, None, fn) for s in range(10))
        b = out[f"{mn}|base"]; r = out[f"{mn}|{nm}"]
        print(compare(f"{mn} {nm}", b, r) if nm != "base" else f"{mn} base: macro {np.mean(b,0)[0]:.4f} micro {np.mean(b,0)[1]:.4f}", flush=True)
        if nm == "3D r8,r12+nearest" or nm == "seq + 3D":
            print("    vs seq-only:", compare("", out[f"{mn}|seq hard5+nearest"], r).split("| d")[1].split("|")[0] if f"{mn}|seq hard5+nearest" in out else "", flush=True)
(RESULTS_DIR / "enc_3d.json").write_text(json.dumps(out))
