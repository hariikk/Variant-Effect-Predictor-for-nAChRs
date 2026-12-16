"""Run CXIII: the final configuration (ExtraTrees + sequence block + non-local 3-D block, settings from argv JSON), 20 seeds of standard 5-fold CV.
Reports (a) the per-seed mean macro/micro-F1 (the honest single-model number) and (b) the seed-averaged out-of-fold probabilities (a bagged ensemble: pooled macro/micro, confusion matrix, per species, per subunit).
python scripts/run_cxiii_final_oof.py n_jobs '{"min_samples_leaf": 2}' tag"""
import sys, json
from joblib import Parallel, delayed
from exp_common_plus import *
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
from vep_nachr2.features.spatial_encoding import spatial_encoding
df, X, y, is_new = load_plus("plus3"); gene = df.subunit.values; pos = df.position.values.astype(float); D3 = np.load(RESULTS_DIR / "d3_plus3.npy")
def oof(s, cfg, enc):
    kw = dict(n_estimators=500, class_weight="balanced_subsample", min_samples_leaf=3, n_jobs=1, random_state=s); kw.update(cfg); P = np.zeros((len(y), 3))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        A, B = [X[tr]], [X[te]]
        if enc: A += [neighbour_encoding(tr, tr, gene, pos, y, loo=True), spatial_encoding(tr, tr, D3, pos, y, loo=True)]; B += [neighbour_encoding(te, tr, gene, pos, y, loo=False), spatial_encoding(te, tr, D3, pos, y, loo=False)]
        P[te] = ExtraTreesClassifier(**kw).fit(np.hstack(A), y[tr]).predict_proba(np.hstack(B))
    return P
nj = int(sys.argv[1]); cfg = json.loads(sys.argv[2]); tag = sys.argv[3]; out = {}
for name, enc in (("final", True), ("base", False)):
    Ps = np.array(Parallel(n_jobs=nj)(delayed(oof)(s, cfg, enc) for s in range(20)))
    per = np.array([sc(y, P.argmax(1)) for P in Ps]); Pm = Ps.mean(0); yp = Pm.argmax(1)
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    cm = confusion_matrix(y, yp); pr, rc, f, _ = precision_recall_fscore_support(y, yp)
    sp = {s: [f1_score(y[df.species.values == s], yp[df.species.values == s], average="macro"), f1_score(y[df.species.values == s], yp[df.species.values == s], average="micro")] for s in ("human", "mouse", "rat")}
    gg = {g: [int((gene == g).sum()), f1_score(y[gene == g], yp[gene == g], average="macro"), f1_score(y[gene == g], yp[gene == g], average="micro")] for g in sorted(set(gene))}
    out[name] = dict(per_seed=per.tolist(), pooled=sc(y, yp), cm=cm.tolist(), prec=pr.tolist(), rec=rc.tolist(), species=sp, gene=gg)
    print(f"{name}: per-seed macro {per[:,0].mean():.4f} micro {per[:,1].mean():.4f} | pooled bagged macro {out[name]['pooled'][0]:.4f} micro {out[name]['pooled'][1]:.4f} | recall {np.round(rc,3)} precision {np.round(pr,3)}", flush=True)
(RESULTS_DIR / f"final_oof_{tag}.json").write_text(json.dumps(out))
