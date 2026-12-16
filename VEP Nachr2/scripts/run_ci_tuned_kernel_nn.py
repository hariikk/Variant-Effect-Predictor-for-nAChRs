"""Run CI: give the non-tree families a fair chance - nested-CV tuned RBF-SVM (grid over C, gamma), nested-CV tuned logistic regression (C), and a bagged ensemble of 15 MLPs (2x64, weight decay, random restarts) - all WITH the Run 54 encoding.
Standard 5-fold CV, v3 table, 10 seeds.   python scripts/run_ci_tuned_kernel_nn.py [n_jobs]"""
import sys, json
from joblib import Parallel, delayed
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from exp_common_plus import *
from vep_nachr2.features.neighbour_encoding import add_neighbour_encoding
df, X, y, is_new = load_plus("plus3"); gene = df.subunit.values; pos = df.position.values.astype(float)
def make(name, s):
    if name == "SVM RBF (tuned C, gamma)": return GridSearchCV(make_pipeline(RobustScaler(), SVC(class_weight="balanced")), {"svc__C": [0.3, 1, 3, 10, 30], "svc__gamma": [0.0005, 0.002, 0.008, 0.03]}, cv=3, scoring="f1_macro", n_jobs=1)
    if name == "Logistic regression (tuned C)": return GridSearchCV(make_pipeline(RobustScaler(), LogisticRegression(max_iter=4000, class_weight="balanced")), {"logisticregression__C": [0.003, 0.01, 0.03, 0.1, 0.3, 1]}, cv=3, scoring="f1_macro", n_jobs=1)
class BagMLP:
    def __init__(s, seed): s.seed = seed
    def fit(s, X, y):
        rng = np.random.RandomState(s.seed); s.m = []
        for k in range(15):
            b = rng.choice(len(X), len(X)); sc_ = RobustScaler().fit(X[b])
            s.m.append((sc_, MLPClassifier((64, 64), alpha=0.1, max_iter=500, random_state=rng.randint(1 << 30)).fit(sc_.transform(X[b]), y[b])))
        return s
    def predict(s, X): return np.mean([m.predict_proba(sc_.transform(X)) for sc_, m in s.m], 0).argmax(1)
def run(name, s):
    yp = np.zeros(len(y), int)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        a, b = add_neighbour_encoding(X, tr, te, gene, pos, y); m = BagMLP(s) if name == "Bagged MLP x15" else make(name, s)
        yp[te] = m.fit(a, y[tr]).predict(b)
    return sc(y, yp)
nj = int(sys.argv[1]) if len(sys.argv) > 1 else 8; res = {}
for name in ("Logistic regression (tuned C)", "SVM RBF (tuned C, gamma)", "Bagged MLP x15"):
    res[name] = Parallel(n_jobs=nj)(delayed(run)(name, s) for s in range(10)); a = np.array(res[name])
    print(f"{name}: macro {a[:,0].mean():.4f} micro {a[:,1].mean():.4f} | F1 {a[:,2].mean():.3f}/{a[:,3].mean():.3f}/{a[:,4].mean():.3f}", flush=True)
(RESULTS_DIR / "tuned_kernel_nn.json").write_text(json.dumps(res))
