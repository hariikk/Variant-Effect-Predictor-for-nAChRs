"""Why is micro-F1 (0.72) so close to macro-F1 (0.70) for the final model? Supervisor's question (micro should be more imbalance-sensitive).
Out-of-fold predictions of the final headline pipeline (ExtraTrees msl2 + in-fold sequence and 3-D neighbour blocks, plus3 table, 10 seeds), plus:
  * per-class precision / recall / F1 / support, confusion matrix, balanced accuracy, weighted-F1, exact micro-macro decomposition
  * same pipeline WITHOUT class balancing (class_weight=None) -> does the gap widen when the model leans on the majority class?
  * trivial baselines (always-LOF, prior-sampling, stratified random)
  * imbalance sweep: resample the SAME out-of-fold predictions to LOF shares 33%..95% -> micro and macro as the test mix changes
  * row-bootstrap CI of the micro-macro gap
python -X utf8 scripts/audit_micro_macro.py n_jobs"""
import sys, json
from joblib import Parallel, delayed
from exp_common_plus import *
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, balanced_accuracy_score, matthews_corrcoef
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
from vep_nachr2.features.spatial_encoding import spatial_encoding
import pandas as pd
VER = "plus3"
def load(ver):
    df, _ = L.dedupe_variants(L.load_mutation_data(data_file=f"{ver}/final_mapped.xlsx")); df = df.reset_index(drop=True)
    X = np.load(RESULTS_DIR / f"{ver}_X.npz")["X"]; assert len(X) == len(df)
    return df, X, df.effect.map(LAB).values, np.load(RESULTS_DIR / f"d3_{ver}.npy")
def build(X, D3, gene, pos, y, tr, te):
    A = np.hstack([X[tr], neighbour_encoding(tr, tr, gene, pos, y, loo=True), spatial_encoding(tr, tr, D3, pos, y, loo=True)])
    B = np.hstack([X[te], neighbour_encoding(te, tr, gene, pos, y, loo=False), spatial_encoding(te, tr, D3, pos, y, loo=False)]); return A, B
def oof(s, cw):
    df, X, y, D3 = load(VER); gene = df.subunit.values; pos = df.position.values.astype(float); yp = np.zeros(len(y), int)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(np.arange(len(y)), y):
        A, B = build(X, D3, gene, pos, y, tr, te)
        yp[te] = ExtraTreesClassifier(500, class_weight=cw, min_samples_leaf=2, n_jobs=1, random_state=s).fit(A, y[tr]).predict(B)
    return yp
def metrics(y, yp):
    p, r, f, sup = precision_recall_fscore_support(y, yp, labels=[0, 1, 2], zero_division=0)
    return dict(micro=f1_score(y, yp, average="micro"), macro=f1_score(y, yp, average="macro"), weighted=f1_score(y, yp, average="weighted"), bacc=balanced_accuracy_score(y, yp),
                mcc=matthews_corrcoef(y, yp), P=p, R=r, F=f, support=sup)
nj = int(sys.argv[1]); df, X, y, D3 = load(VER); N = len(y); names = ["LOF", "NNE", "GOF"]; share = np.bincount(y) / N
print(f"table {VER}: N={N}, class shares LOF/NNE/GOF = {share.round(3).tolist()}, imbalance ratio majority:minority = {share.max()/share.min():.2f}")
out = {}
for tag, cw in [("balanced_subsample", "balanced_subsample"), ("no_class_weight", None)]:
    YP = np.array(Parallel(n_jobs=nj)(delayed(oof)(s, cw) for s in range(10))); out[tag] = YP.tolist()
    M = [metrics(y, yp) for yp in YP]
    avg = lambda k: np.mean([m[k] for m in M], 0)
    print(f"\n### {tag} (10 seeds)\nmicro {avg('micro'):.4f}  macro {avg('macro'):.4f}  weighted-F1 {avg('weighted'):.4f}  balanced-acc (macro recall) {avg('bacc'):.4f}  MCC {avg('mcc'):.4f}  gap micro-macro {avg('micro')-avg('macro'):+.4f}")
    print("| class | share | precision | recall | F1 |\n|---|---:|---:|---:|---:|")
    for i, n in enumerate(names): print(f"| {n} | {share[i]:.3f} | {avg('P')[i]:.3f} | {avg('R')[i]:.3f} | {avg('F')[i]:.3f} |")
    F = avg("F"); decomp = sum((share[i] - 1 / 3) * F[i] for i in range(3))
    print(f"decomposition: weighted-F1 - macro-F1 = sum_c (share_c - 1/3) * F1_c = {decomp:+.4f}  (check {avg('weighted')-avg('macro'):+.4f})")
    cm = sum(confusion_matrix(y, yp, labels=[0, 1, 2]) for yp in YP) / len(YP)
    print("mean confusion matrix (rows=true LOF/NNE/GOF, cols=pred):\n", np.round(cm, 1))
    print("predicted share LOF/NNE/GOF:", (cm.sum(0) / N).round(3).tolist(), "  true share:", share.round(3).tolist())
    if tag == "balanced_subsample":
        rng = np.random.default_rng(0); gaps = []
        for b in range(2000):
            ii = rng.integers(0, N, N); yp = YP[b % 10]; gaps.append(f1_score(y[ii], yp[ii], average="micro") - f1_score(y[ii], yp[ii], average="macro"))
        print(f"row-bootstrap 95% CI of micro-macro gap: {np.percentile(gaps,2.5):+.3f} .. {np.percentile(gaps,97.5):+.3f}")
        # imbalance sweep: resample OOF predictions (all 10 seeds) to a target LOF share, other two classes equal
        print("\nimbalance sweep (same predictions, test set resampled to a target class mix; 10 seeds x 200 resamples)\n| LOF share | NNE/GOF share each | micro | macro | micro-macro | always-LOF micro | always-LOF macro |\n|---:|---:|---:|---:|---:|---:|---:|")
        idx = [np.where(y == c)[0] for c in range(3)]; n_tot = 3000; rng = np.random.default_rng(1)
        sweep = []
        for sl in [0.333, 0.484, 0.60, 0.70, 0.80, 0.90, 0.95]:
            sh = [sl, (1 - sl) / 2, (1 - sl) / 2]; mi, ma, ai, am = [], [], [], []
            for _ in range(200):
                s = rng.integers(0, 10); ii = np.concatenate([rng.choice(idx[c], int(round(n_tot * sh[c]))) for c in range(3)]); yt, yp = y[ii], YP[s][ii]
                mi.append(f1_score(yt, yp, average="micro")); ma.append(f1_score(yt, yp, average="macro")); ai.append(f1_score(yt, np.zeros_like(yt), average="micro")); am.append(f1_score(yt, np.zeros_like(yt), average="macro"))
            sweep.append((sl, np.mean(mi), np.mean(ma), np.mean(ai), np.mean(am)))
            print(f"| {sl:.3f} | {(1-sl)/2:.3f} | {np.mean(mi):.3f} | {np.mean(ma):.3f} | {np.mean(mi)-np.mean(ma):+.3f} | {np.mean(ai):.3f} | {np.mean(am):.3f} |")
        out["sweep"] = sweep
# trivial baselines on the real table
rng = np.random.default_rng(2)
al = np.zeros(N, int); pr = rng.choice(3, N, p=share); st = rng.permutation(y)
print("\n### trivial baselines on the real label mix\n| predictor | micro | macro |\n|---|---:|---:|")
for n, yp in [("always LOF", al), ("random from class prior", pr), ("shuffled true labels (stratified random)", st)]:
    print(f"| {n} | {f1_score(y, yp, average='micro'):.3f} | {f1_score(y, yp, average='macro'):.3f} |")
json.dump(out, open(RESULTS_DIR / "audit_micro_macro.json", "w"))
