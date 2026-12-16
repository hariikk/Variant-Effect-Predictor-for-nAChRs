"""Controls for the provenance columns of run_cxxix: (a) original 763 rows only (20 seeds); (b) shuffle control - the provenance columns
permuted within each subunit (3 shuffles x 10 seeds), which keeps their per-subunit frequencies but cuts the link to the row; (c) per-species macro-F1
with and without the columns; (d) gain with the species flag removed.   python scripts/run_cxxx_provenance_checks.py"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import run_cxxix_provenance as P
from screen_arms import *
df_, y_ = df, y; PROV = np.c_[P.assay, P.clin]
_, _, _, is_new = load_plus("plus3"); orig = np.where(~is_new)[0]
SPc = [COL["species_human"], COL["species_mouse"], COL["species_rat"]]
def cv(Xb, s, idx):
    yp = np.zeros(len(y), int)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=s).split(idx, y[idx]):
        tr, ts = idx[a], idx[b]
        A = np.hstack([Xb[tr], neighbour_encoding(tr, tr, gene, pos, y, loo=True), spatial_encoding(tr, tr, D3, pos, y, loo=True)])
        B = np.hstack([Xb[ts], neighbour_encoding(ts, tr, gene, pos, y, loo=False), spatial_encoding(ts, tr, D3, pos, y, loo=False)])
        yp[ts] = ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=s).fit(A, y[tr]).predict(B)
    return yp
def job(kind, s, sh=0):
    full = np.arange(len(y)); sp = df.species.values
    if kind == "orig_ref": yp = cv(X, s, orig); idx = orig
    elif kind == "orig_prov": yp = cv(np.hstack([X, PROV]), s, orig); idx = orig
    elif kind == "full_ref": yp = cv(X, s, full); idx = full
    elif kind == "full_prov": yp = cv(np.hstack([X, PROV]), s, full); idx = full
    elif kind == "shuffled":
        rng = np.random.default_rng(500 + sh); Q = PROV.copy()
        for g in np.unique(gene):
            i = np.where(gene == g)[0]; Q[i] = PROV[rng.permutation(i)]
        yp = cv(np.hstack([X, Q]), s, full); idx = full
    elif kind == "nosp_ref": yp = cv(X[:, [i for i in range(X.shape[1]) if i not in SPc]], s, full); idx = full
    elif kind == "nosp_prov": yp = cv(np.hstack([X[:, [i for i in range(X.shape[1]) if i not in SPc]], PROV]), s, full); idx = full
    r = sc(y[idx], yp[idx]); per = {k: f1_score(y[idx][sp[idx] == k], yp[idx][sp[idx] == k], average="macro") for k in ("human", "mouse", "rat")}
    return kind, s, sh, r, per
jobs = [("orig_ref", s, 0) for s in range(20)] + [("orig_prov", s, 0) for s in range(20)] + [(k, s, 0) for k in ("full_ref", "full_prov", "nosp_ref", "nosp_prov") for s in range(10)] + [("shuffled", s, sh) for sh in range(3) for s in range(10)]
res = Parallel(n_jobs=14)(delayed(job)(*j) for j in jobs)
R = lambda k: (np.array([r[3] for r in res if r[0] == k]).reshape(3, 10, -1).mean(0) if k == "shuffled" else np.array([r[3] for r in res if r[0] == k])); PS = lambda k, sp: np.mean([r[4][sp] for r in res if r[0] == k])
json.dump({k: R(k).tolist() for k in ("orig_ref", "orig_prov", "full_ref", "full_prov", "nosp_ref", "nosp_prov", "shuffled")} | {"per_species": {k: {s: PS(k, s) for s in ("human", "mouse", "rat")} for k in ("full_ref", "full_prov", "nosp_ref", "nosp_prov")}}, open(RESULTS_DIR / "provenance_checks.json", "w"))
H = "| arm | macro-F1 | micro-F1 | accuracy | NNE-F1 | LOF-F1 | GOF-F1 | change | p-value |\n|---|---|---|---|---|---|---|---|---|"; print(H)
def row(lab, k, ref):
    r = R(k); b = R(ref); print(f"| {lab} | {r[:,0].mean():.4f} | {r[:,1].mean():.4f} | {r[:,1].mean():.4f} | {r[:,3].mean():.3f} | {r[:,2].mean():.3f} | {r[:,4].mean():.3f} | " + ("| |" if k == ref else f"{r[:,0].mean()-b[:,0].mean():+.4f} | {paired_greater(r[:,0], b[:,0])[1]:.3f} |"))
row("original 763 rows: ref", "orig_ref", "orig_ref"); row("original 763 rows: + provenance", "orig_prov", "orig_ref")
row("943 rows: ref", "full_ref", "full_ref"); row("943 rows: + provenance", "full_prov", "full_ref"); row("943 rows: + provenance shuffled within subunit (30 runs)", "shuffled", "full_ref")  # shuffled = mean over the 3 shuffles, per seed
row("943 rows, species flag removed: ref", "nosp_ref", "nosp_ref"); row("943 rows, species flag removed: + provenance", "nosp_prov", "nosp_ref")
print("\nper-species macro-F1:", {k: {s: round(v, 3) for s, v in d.items()} for k, d in {k: {s: PS(k, s) for s in ("human", "mouse", "rat")} for k in ("full_ref", "full_prov", "nosp_ref", "nosp_prov")}.items()})
