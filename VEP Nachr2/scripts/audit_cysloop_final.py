"""Do the 47 structure-mapped Cys-loop homolog rows (GABRB3 Absalom 2022 + a few GlyR/GABA-A rows, mapped onto human CHRNA7) help the FINAL pipeline?
Final pipeline = ExtraTrees(500, balanced_subsample, msl2) + in-fold sequence-neighbour block + in-fold 3-D neighbour block on the plus5 table, standard 5-fold CV, 10 seeds.
Aug rows are TRAINING-ONLY (never in a test fold); gene one-hot zeroed for them. Arms:
  base            no aug rows
  B  trees only   aug rows added to the training set, but NOT counted as neighbours of any row
  C  neighbours   aug rows also count as labelled neighbours (as CHRNA7 positions) in both encoding blocks
  C-strict        like C but only identical_wt/core rows (31)
  D  shuffled     like C with the aug labels permuted (control: same rows/positions, no label information)
python -X utf8 scripts/audit_cysloop_final.py n_jobs"""
import sys, json
from joblib import Parallel, delayed
from exp_common_plus import *
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
from vep_nachr2.features.spatial_encoding import spatial_encoding
from vep_nachr2.features.orchestrator import FeatureOrchestrator
from vep_nachr2.stats import paired_greater
import pandas as pd
VER = "plus5aug"
df, _ = L.dedupe_variants(L.load_mutation_data(data_file=f"{VER}/final_mapped.xlsx")); df = df.reset_index(drop=True)
X0 = np.load(RESULTS_DIR / f"{VER}_X.npz")["X"]; D3 = np.load(RESULTS_DIR / f"d3_{VER}.npy"); assert len(X0) == len(df)
y = df.effect.map(LAB).values; gene = df.subunit.values; pos = df.position.values.astype(float)
aug = (df.entry_by.values == "cysloop_aug_v3"); gold = np.where(~aug)[0]; ia = np.where(aug)[0]
names = FeatureOrchestrator(verbose=False).get_feature_names(); GC = [i for i, n in enumerate(names) if n.startswith("subunit_")]
X = X0.copy(); X[np.ix_(ia, GC)] = 0
aq = pd.read_csv(ROOT / "data/raw/cysloop_aug_v3.csv", dtype={"pmid": str}); mqk = {(int(r.position), r.wildtype_aa, r.variant_aa): r.map_quality for r in aq.itertuples()}
mq = np.array([mqk.get((int(p), w, m), "") for p, w, m in zip(pos, df.wildtype_aa, df.variant_aa)]); strict = ia[np.isin(mq[ia], ["identical_wt", "core"])]
print(f"table {VER}: {len(df)} rows = {len(gold)} nAChR + {len(ia)} aug ({int((y[ia]==0).sum())} LOF / {int((y[ia]==1).sum())} NNE / {int((y[ia]==2).sum())} GOF); strict {len(strict)}; gene cols zeroed: {len(GC)}", flush=True)
def blocks(q, pool, yy, loo): return np.hstack([X[q], neighbour_encoding(q, pool, gene, pos, yy, loo=loo), spatial_encoding(q, pool, D3, pos, yy, loo=loo)])
def run(s, arm):
    yp = np.zeros(len(gold), int); yy = y.copy(); rng = np.random.default_rng(1000 + s)
    if arm == "D shuffled": yy[ia] = rng.permutation(yy[ia])
    for tri, tei in StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(len(gold)), y[gold]):
        tr, te = gold[tri], gold[tei]
        if arm == "base": A, B = blocks(tr, tr, yy, True), blocks(te, tr, yy, False); ytr = yy[tr]
        else:
            ax = strict if arm == "C-strict" else ia; trall = np.concatenate([tr, ax])
            if arm == "B trees only": A = np.vstack([blocks(tr, tr, yy, True), blocks(ax, tr, yy, False)]); B = blocks(te, tr, yy, False)
            else: pool = trall; A = blocks(trall, pool, yy, True); B = blocks(te, pool, yy, False)
            ytr = yy[trall]
        yp[tei] = ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=s).fit(A, ytr).predict(B)
    return sc(y[gold], yp)
nj = int(sys.argv[1]); res = {}
for arm in ["base", "B trees only", "C neighbours", "C-strict", "D shuffled"]:
    res[arm] = np.array(Parallel(n_jobs=nj)(delayed(run)(s, arm) for s in range(10))); r = res[arm]
    print(f"{arm:14s} macro {r[:,0].mean():.4f} micro {r[:,1].mean():.4f} LOF {r[:,2].mean():.3f} NNE {r[:,3].mean():.3f} GOF {r[:,4].mean():.3f}", flush=True)
print("\n| arm | n aug | macro-F1 | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | delta macro | p (paired, one-sided, aug > base) |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for arm, r in res.items():
    na = {"base": 0, "B trees only": len(ia), "C neighbours": len(ia), "C-strict": len(strict), "D shuffled": len(ia)}[arm]
    p = "" if arm == "base" else f"{paired_greater(r[:,0], res['base'][:,0])[1]:.3f}"
    print(f"| {arm} | {na} | {r[:,0].mean():.4f} | {r[:,1].mean():.4f} | {r[:,1].mean():.4f} | {r[:,3].mean():.3f} | {r[:,2].mean():.3f} | {r[:,4].mean():.3f} | {r[:,0].mean()-res['base'][:,0].mean():+.4f} | {p} |")
json.dump({k: v.tolist() for k, v in res.items()}, open(RESULTS_DIR / "audit_cysloop_final.json", "w"))
