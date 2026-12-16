"""Complete evaluation + ablation of the final model on one table version.
Model: ExtraTrees (500, balanced_subsample, min_samples_leaf=2) = the project's final model; same three CV protocols as current_results_table.py:
  random = stratified 5-fold | paper = StratifiedGroupKFold on make_paper_group_key | gene = leave-one-subunit-out (split fixed, seed varies the model)
Metrics per run (out-of-fold, every row predicted once): macro/micro/weighted F1, balanced accuracy, MCC, Cohen kappa, ROC-AUC (OvR macro), PR-AUC (OvR macro),
log-loss, per-class precision / recall / F1 (0=LOF, 1=NNE, 2=GOF), confusion matrix.
Arm families ("--set all"): headline (4), drop-one-group, combined-group drops, block ablations, keep-only-one-group, cumulative forward, learners (RF/CatBoost/LogReg/baselines), species training sets.
Results: results/final_eval_<ver>_<set>.jsonl (one line per (cv, seed), resumable).
python -X utf8 scripts/final_eval.py <ver> [headline|all] [n_seeds] [n_jobs]"""
import sys, json, time, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from exp_common_plus import *
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (f1_score, precision_recall_fscore_support, balanced_accuracy_score, matthews_corrcoef, cohen_kappa_score, roc_auc_score,
                             average_precision_score, log_loss, confusion_matrix, accuracy_score)
from sklearn.preprocessing import label_binarize, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from vep_nachr2.data.loader import make_paper_group_key
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
from vep_nachr2.features.spatial_encoding import spatial_encoding
from vep_nachr2.features.provenance import provenance_columns

VER = sys.argv[1]; SET = sys.argv[2] if len(sys.argv) > 2 else "all"
NS = int(sys.argv[3]) if len(sys.argv) > 3 else 10; NJ = int(sys.argv[4]) if len(sys.argv) > 4 else 14
df, X, y, _ = load_plus(VER)
gene = df.subunit.values; pos = df.position.values.astype(float); spc = df.species.values; D3 = np.load(RESULTS_DIR / f"d3_{VER}.npy")
G = make_paper_group_key(df); PROV = provenance_columns(df.technique, df.pathology); N = len(y)

G_COLS = {"physchem": range(0, 24), "substitution": range(24, 27), "position": [27], "subunit_id": range(28, 44), "species_id": range(44, 47), "conservation": range(47, 50),
          "structural": range(50, 57), "esm2_effect": [57, 58], "esm2_pcs": range(59, 75), "gnm_gating": range(75, 78), "allosteric": range(78, 82)}
COMBO = {"identity (position+subunit+species)": ["position", "subunit_id", "species_id"], "AA properties (physchem+substitution)": ["physchem", "substitution"],
         "ESM-2 (effect+PCs)": ["esm2_effect", "esm2_pcs"], "3-D structure (structural+GNM+allosteric)": ["structural", "gnm_gating", "allosteric"]}
ALL = list(range(82)); assert X.shape[1] == 82
cols_without = lambda *gs: [i for i in ALL if i not in {j for g in gs for j in G_COLS[g]}]
cols_only = lambda *gs: sorted({j for g in gs for j in G_COLS[g]})
def A(cols=ALL, seq=0, sp=0, pv=0, model="ET", tr_sp=None, te_sp=None, fam=""): return dict(cols=cols, seq=seq, sp=sp, pv=pv, model=model, tr_sp=tr_sp, te_sp=te_sp, fam=fam)
ARMS = {"base82": A(fam="headline"), "base82+seq": A(seq=1, fam="headline"), "full": A(seq=1, sp=1, fam="headline"), "full+provenance": A(seq=1, sp=1, pv=1, fam="headline")}
if SET == "all":
    for g in G_COLS: ARMS[f"full - {g}"] = A(cols_without(g), 1, 1, fam="drop-one group")
    for n, gs in COMBO.items(): ARMS[f"full - {n}"] = A(cols_without(*gs), 1, 1, fam="drop combined group")
    ARMS["full - seq block"] = A(sp=1, fam="blocks"); ARMS["blocks only (no base features)"] = A([], 1, 1, fam="blocks"); ARMS["provenance only"] = A([], 0, 0, 1, fam="blocks")
    for g in G_COLS: ARMS[f"only {g}"] = A(cols_only(g), fam="keep-only group")
    for n, gs in COMBO.items(): ARMS[f"only {n}"] = A(cols_only(*gs), fam="keep-only group")
    order = list(G_COLS)
    for i in range(1, len(order) - 1): ARMS[f"cumulative to {order[i]}"] = A(cols_only(*order[:i + 1]), fam="cumulative")
    for m in ("RF", "CB", "LR", "GENEMAJ", "MAJ"): ARMS[f"full [{m}]"] = A(seq=1, sp=1, model=m, fam="learner")
    for nm, tr in {"human only": ["human"], "human+mouse": ["human", "mouse"], "human+rat": ["human", "rat"], "all species": None}.items():
        ARMS[f"train {nm} -> test human"] = A(seq=1, sp=1, tr_sp=tr, te_sp="human", fam="species")


def splits(cv, s):
    if cv == "random": return list(StratifiedKFold(5, shuffle=True, random_state=s).split(X, y))
    if cv == "paper": return list(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, G))
    return [(np.where(gene != g)[0], np.where(gene == g)[0]) for g in sorted(set(gene))]


def fit_proba(model, Atr, ytr, Ate, s, gtr, gte):
    if model in ("MAJ", "GENEMAJ"):
        pri = np.bincount(ytr, minlength=3) / len(ytr)
        if model == "MAJ": return np.tile(pri, (len(Ate), 1))
        out = np.tile(pri, (len(Ate), 1))
        for g in set(gte):
            m = gtr == g
            if m.sum(): out[gte == g] = (np.bincount(ytr[m], minlength=3) + pri) / (m.sum() + 1)
        return out
    if model == "ET": m = ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=s)
    elif model == "RF": m = RandomForestClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=1, random_state=s)
    elif model == "CB": m = CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, auto_class_weights="Balanced", verbose=0, random_seed=s, thread_count=1)
    else: m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", C=0.5))
    m.fit(Atr, ytr); p = np.asarray(m.predict_proba(Ate)); out = np.zeros((len(Ate), 3)); out[:, np.asarray(m.classes_).astype(int)] = p
    return out


def metrics(yt, yp, pr):
    L3 = [0, 1, 2]; pc, rc, f1c, _ = precision_recall_fscore_support(yt, yp, labels=L3, zero_division=0); Y = label_binarize(yt, classes=L3)
    return dict(macro_f1=float(f1_score(yt, yp, average="macro")), micro_f1=float(accuracy_score(yt, yp)), weighted_f1=float(f1_score(yt, yp, average="weighted")),
                bal_acc=float(balanced_accuracy_score(yt, yp)), mcc=float(matthews_corrcoef(yt, yp)), kappa=float(cohen_kappa_score(yt, yp)),
                roc_auc=float(roc_auc_score(Y, pr, average="macro")), pr_auc=float(average_precision_score(Y, pr, average="macro")), logloss=float(log_loss(yt, np.clip(pr, 1e-6, 1), labels=L3)),
                f1=f1c.tolist(), prec=pc.tolist(), rec=rc.tolist(), cm=confusion_matrix(yt, yp, labels=L3).ravel().tolist(), n=int(len(yt)))


def run_task(cv, s):
    store = {a: (np.full(N, -1), np.zeros((N, 3))) for a in ARMS}
    for tr, ts in splits(cv, s):
        cache = {}
        for a, sp in ARMS.items():
            tr_a = tr if sp["tr_sp"] is None else tr[np.isin(spc[tr], sp["tr_sp"])]
            ts_a = ts if sp["te_sp"] is None else ts[spc[ts] == sp["te_sp"]]
            if len(ts_a) == 0: continue
            c = cache.setdefault((tuple(sp["tr_sp"] or ()), sp["te_sp"]), {}); Atr, Ate = [X[tr_a][:, sp["cols"]]], [X[ts_a][:, sp["cols"]]]
            if sp["seq"]:
                if "seq" not in c: c["seq"] = (neighbour_encoding(tr_a, tr_a, gene, pos, y, loo=True), neighbour_encoding(ts_a, tr_a, gene, pos, y, loo=False))
                Atr.append(c["seq"][0]); Ate.append(c["seq"][1])
            if sp["sp"]:
                if "sp" not in c: c["sp"] = (spatial_encoding(tr_a, tr_a, D3, pos, y, loo=True), spatial_encoding(ts_a, tr_a, D3, pos, y, loo=False))
                Atr.append(c["sp"][0]); Ate.append(c["sp"][1])
            if sp["pv"]: Atr.append(PROV[tr_a]); Ate.append(PROV[ts_a])
            pr = fit_proba(sp["model"], np.hstack(Atr), y[tr_a], np.hstack(Ate), s, gene[tr_a], gene[ts_a])
            store[a][0][ts_a] = pr.argmax(1); store[a][1][ts_a] = pr
    res = {}
    for a, (yp, pr) in store.items():
        m = yp >= 0; res[a] = metrics(y[m], yp[m], pr[m])
        if s == 0 and ARMS[a]["fam"] == "headline": res[a]["oof_idx"] = np.where(m)[0].tolist(); res[a]["oof_pred"] = yp[m].tolist()
    return cv, s, res


if __name__ == "__main__":
    out = RESULTS_DIR / f"final_eval_{VER}_{SET}.jsonl"; done = set()
    if out.exists():
        for ln in out.read_text().splitlines():
            try: j = json.loads(ln); done.add((j["cv"], j["seed"]))
            except Exception: pass
    todo = [(cv, s) for cv in ("gene", "paper", "random") for s in range(NS) if (cv, s) not in done]
    print(VER, SET, "rows", N, "arms", len(ARMS), "tasks", len(todo), "classes", np.bincount(y).tolist(), flush=True); t0 = time.time()
    for cv, s, res in Parallel(n_jobs=NJ, return_as="generator_unordered")(delayed(run_task)(cv, s) for cv, s in todo):
        with out.open("a") as f: f.write(json.dumps({"cv": cv, "seed": s, "arms": res}) + "\n")
        print(f"done {cv} seed {s}  full macro={res['full']['macro_f1']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    print("ALL DONE", flush=True)
