"""Audit: (1) headline CV on the v4 table (conflicts removed, bogus PMIDs cleaned, hunt rows added) vs the v3 table, same final ET + both neighbour blocks, 10 seeds;
(2) PROSPECTIVE test: the hunt rows were found after all model selection, so train on the other rows and predict them (no selection bias; n is small).
python -X utf8 scripts/audit_plus4_ab.py n_jobs"""
import sys, json
from joblib import Parallel, delayed
from exp_common_plus import *
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
from vep_nachr2.features.spatial_encoding import spatial_encoding
import pandas as pd
def load(ver):
    df, _ = L.dedupe_variants(L.load_mutation_data(data_file=f"{ver}/final_mapped.xlsx")); df = df.reset_index(drop=True)
    X = np.load(RESULTS_DIR / f"{ver}_X.npz")["X"]; assert len(X) == len(df), (ver, len(X), len(df))
    return df, X, df.effect.map(LAB).values, np.load(RESULTS_DIR / f"d3_{ver}.npy")
def build(X, D3, gene, pos, y, tr, te):
    A = np.hstack([X[tr], neighbour_encoding(tr, tr, gene, pos, y, loo=True), spatial_encoding(tr, tr, D3, pos, y, loo=True)])
    B = np.hstack([X[te], neighbour_encoding(te, tr, gene, pos, y, loo=False), spatial_encoding(te, tr, D3, pos, y, loo=False)]); return A, B
def cv(ver, s):
    df, X, y, D3 = load(ver); gene = df.subunit.values; pos = df.position.values.astype(float); yp = np.zeros(len(y), int)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(len(y)), y):
        A, B = build(X, D3, gene, pos, y, tr, te); yp[te] = ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=s).fit(A, y[tr]).predict(B)
    return sc(y, yp)
nj = int(sys.argv[1]); out = {}
for ver in ("plus3", "plus4"):
    r = np.array(Parallel(n_jobs=nj)(delayed(cv)(ver, s) for s in range(10))); out[ver] = r.tolist()
    print(f"{ver}: macro {r[:,0].mean():.4f} micro {r[:,1].mean():.4f} F1 LOF/NNE/GOF {r[:,2].mean():.3f}/{r[:,3].mean():.3f}/{r[:,4].mean():.3f}  (n rows = {len(load(ver)[0])})", flush=True)
# prospective test
df, X, y, D3 = load("plus4"); gene = df.subunit.values; pos = df.position.values.astype(float)
old, _ = L.dedupe_variants(L.load_mutation_data(data_file="plus3/final_mapped.xlsx"))
okey = set(zip(old.species, old.subunit, old.position.astype(int), old.wildtype_aa, old.variant_aa))
hunt = pd.read_csv(ROOT / "data/raw/new_literature/candidates_hunt_20261214.csv", dtype={"pmid": str}); hp = set(hunt.pmid)
isnew = np.array([(k not in okey) and (str(p).split(";")[0].strip() in hp or any(t in hp for t in str(p).replace(" ", "").split(";"))) for k, p in zip(zip(df.species, df.subunit, df.position.astype(int), df.wildtype_aa, df.variant_aa), df.pmid)])
print("hunt rows in v4 table:", int(isnew.sum()))
tr = np.where(~isnew)[0]; te = np.where(isnew)[0]; P = []
for s in range(20):
    A, B = build(X, D3, gene, pos, y, tr, te); P.append(ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=nj, random_state=s).fit(A, y[tr]).predict_proba(B))
pr = np.mean(P, 0).argmax(1); inv = {0: "LOF", 1: "NNE", 2: "GOF"}
print(f"prospective: n={len(te)} accuracy {np.mean(pr == y[te]):.3f} macro-F1 {f1_score(y[te], pr, average='macro'):.3f} (class counts {np.bincount(y[te], minlength=3).tolist()}; majority-class accuracy {np.bincount(y[te]).max()/len(te):.3f})")
tab = pd.DataFrame({"species": df.species.values[te], "gene": gene[te], "pos": pos[te].astype(int), "wt": df.wildtype_aa.values[te], "mt": df.variant_aa.values[te], "label": [inv[i] for i in y[te]], "pred": [inv[i] for i in pr], "pmid": df.pmid.values[te]})
print(tab.to_string(index=False)); tab.to_csv(RESULTS_DIR / "audit_prospective_hunt_rows.csv", index=False); json.dump(out, open(RESULTS_DIR / "audit_plus4_ab.json", "w"))
