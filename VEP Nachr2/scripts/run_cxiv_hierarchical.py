"""Run CXIV: decomposing the 3-class problem with ExtraTrees (leaf 2, both blocks): one-vs-rest, and three two-stage hierarchies.
multi = ordinary 3-class model (reference). ovr = three binary models, probabilities normalised. h_lof = LOF vs rest, then NNE vs GOF among the rest. h_nne = NNE vs rest, then LOF vs GOF. h_gof = GOF vs rest, then LOF vs NNE.
python scripts/run_cxiv_hierarchical.py n_jobs seed0 seed1"""
import sys, json
from joblib import Parallel, delayed
from exp_common_plus import *
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
from vep_nachr2.features.spatial_encoding import spatial_encoding
df, X, y, is_new = load_plus("plus3"); gene = df.subunit.values; pos = df.position.values.astype(float); D3 = np.load(RESULTS_DIR / "d3_plus3.npy")
def et(s): return ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=s)
def p1(m, Xte): return m.predict_proba(Xte)[:, list(m.classes_).index(1)]
def predict(arm, Xtr, ytr, Xte, s):
    if arm == "multi": return et(s).fit(Xtr, ytr).predict_proba(Xte)
    if arm == "ovr":
        P = np.stack([p1(et(s).fit(Xtr, (ytr == c).astype(int)), Xte) for c in range(3)], 1); return P / P.sum(1, keepdims=True)
    first = {"h_lof": 0, "h_nne": 1, "h_gof": 2}[arm]; rest = [c for c in range(3) if c != first]
    pa = p1(et(s).fit(Xtr, (ytr == first).astype(int)), Xte); m = ytr != first
    pb = p1(et(s).fit(Xtr[m], (ytr[m] == rest[1]).astype(int)), Xte)    # P(second class | not first)
    P = np.zeros((len(Xte), 3)); P[:, first] = pa; P[:, rest[1]] = (1 - pa) * pb; P[:, rest[0]] = (1 - pa) * (1 - pb); return P
def one(arm, s):
    yp = np.zeros(len(y), int)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        Xtr = np.hstack([X[tr], neighbour_encoding(tr, tr, gene, pos, y, loo=True), spatial_encoding(tr, tr, D3, pos, y, loo=True)])
        Xte = np.hstack([X[te], neighbour_encoding(te, tr, gene, pos, y, loo=False), spatial_encoding(te, tr, D3, pos, y, loo=False)])
        yp[te] = predict(arm, Xtr, y[tr], Xte, s).argmax(1)
    return sc(y, yp)
nj, S0, S1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); res = {}
for arm in ("multi", "ovr", "h_lof", "h_nne", "h_gof"):
    res[arm] = Parallel(n_jobs=nj)(delayed(one)(arm, s) for s in range(S0, S1)); print(f"{arm}: " + compare(arm, res["multi"], res[arm]), flush=True)
(RESULTS_DIR / f"hier_s{S0}.json").write_text(json.dumps(res))
