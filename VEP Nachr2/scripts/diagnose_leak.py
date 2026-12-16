import sys, warnings, json
warnings.filterwarnings("ignore")
ROOT = r"C:\Users\harik\Downloads\Computational Chemistry\Variant-Effect-Predictor-for-nAChRs\VEP Nachr2"
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from vep_nachr2.data.loader import load_mutation_data, dedupe_variants, make_paper_group_key, _pmid_tokens

OUTD = r"C:\Users\harik\AppData\Local\Temp\claude\s\068899200201\scratchpad"
df_raw = load_mutation_data(data_file="final_mapped.xlsx")
df, _ = dedupe_variants(df_raw)
df = df.reset_index(drop=True)
z = np.load(ROOT + r"\results\paper_cv\features.npz")
X = z["X_dd"]
EMAP = {"LOF": 0, "No net effect": 1, "GOF": 2}
y = df["effect"].map(EMAP).values
n = len(df)
genes = df["subunit"].values
pos = df["position"].values.astype(float)
SEEDS = [0, 1, 2, 3, 4]

# ---------- group builders ----------
def uf_groups(keys_per_row):
    """keys_per_row: list of lists of hashable tokens; rows sharing any token merge."""
    parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    seen = {}
    for i, toks in enumerate(keys_per_row):
        for t in toks:
            if t in seen:
                ra, rb = find(i), find(seen[t])
                if ra != rb: parent[ra] = rb
            else:
                seen[t] = i
    roots = [find(i) for i in range(n)]
    return np.unique(roots, return_inverse=True)[1]

pm = [_pmid_tokens(v) for v in df["pmid"]]
vk = [f"{g}|{p}|{w}|{m}" for g, p, w, m in zip(df.subunit, df.position, df.wildtype_aa, df.variant_aa)]
G = {
    "paper+variant (headline)": make_paper_group_key(df),
    "PMID only": uf_groups([[("p", t) for t in ts] or [("solo", i)] for i, ts in enumerate(pm)]),
    "variant key only": uf_groups([[("v", k)] for k in vk]),
    "gene+position": uf_groups([[("gp", f"{g}|{p}")] for g, p in zip(genes, pos)]),
    "gene": uf_groups([[("g", g)] for g in genes]),
}
G["paper+variant (headline)"] = np.unique(G["paper+variant (headline)"], return_inverse=True)[1]

def splits(mode, seed):
    if mode == "standard":
        return list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))
    return list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, G[mode]))

def mk_rf(seed):
    return RandomForestClassifier(300, class_weight="balanced_subsample", min_samples_leaf=1,
                                  n_jobs=-1, random_state=seed)

def scores(yt, yp):
    return dict(macro=f1_score(yt, yp, average="macro"), micro=f1_score(yt, yp, average="micro"),
                lof=f1_score(yt, yp, labels=[0], average="macro"),
                nne=f1_score(yt, yp, labels=[1], average="macro"),
                gof=f1_score(yt, yp, labels=[2], average="macro"))

def cv_eval(mode, Xm, yv=None, predictor=None):
    yv = y if yv is None else yv
    rows = []
    for s in SEEDS:
        oof = np.zeros(n, int)
        for tr, te in splits(mode, s):
            if predictor is None:
                m = mk_rf(s).fit(Xm[tr], yv[tr]); oof[te] = m.predict(Xm[te])
            else:
                oof[te] = predictor(tr, te)
        rows.append(scores(yv, oof))
    d = pd.DataFrame(rows)
    return d.mean().to_dict(), d.macro.std()

out = {}
# ---------- E0: data structure ----------
tok_n = np.array([len(t) for t in pm])
vc = df.assign(pm=[t[0] if t else "none" for t in pm]).groupby("pm")
sizes = vc.size().sort_values(ascending=False)
purity = vc["effect"].agg(lambda s: s.value_counts().iloc[0] / len(s))
rows_in_multi = sizes[sizes >= 2].sum()
w_purity = (purity * sizes).sum() / sizes.sum()
w_purity_multi = (purity[sizes >= 2] * sizes[sizes >= 2]).sum() / rows_in_multi
gsz = pd.Series(G["paper+variant (headline)"]).value_counts()
out["struct"] = dict(
    n=n, n_pmids=int(len(sizes)), rows_no_pmid=int((tok_n == 0).sum()),
    pmid_size_top10=sizes.head(10).to_dict(),
    rows_in_papers_ge5=int(sizes[sizes >= 5].sum()), rows_in_singletons=int((sizes == 1).sum()),
    weighted_purity_all=float(w_purity), weighted_purity_multi=float(w_purity_multi),
    n_groups_headline=int(len(gsz)), largest_group=int(gsz.iloc[0]), top5_groups=gsz.head(5).tolist(),
)
# NNE concentration
nne = df[df.effect == "No net effect"]
nne_pm = nne["pmid"].astype(str).value_counts()
out["nne"] = dict(n=len(nne), top5_papers=nne_pm.head(5).to_dict(),
                  frac_top5=float(nne_pm.head(5).sum() / len(nne)),
                  papers_with_nne=int(len(nne_pm)))
# papers that are single-label
pl = df.assign(pm=[t[0] if t else "none" for t in pm]).groupby("pm")["effect"].agg(lambda s: tuple(sorted(set(s))))
out["paper_label_sets"] = pl.map(lambda t: "+".join(t)).value_counts().to_dict()
# technique x label
tech = df["technique"].fillna("NA").str.contains("TEVC|two-electrode|oocyte", case=False)
out["technique_tevc_vs_label"] = pd.crosstab(tech, df["effect"]).to_dict()
sp = pd.crosstab(df["species"], df["effect"], normalize="index").round(3).to_dict()
out["species_label_share"] = sp

# ---------- E1: exposure under standard CV ----------
exp = []
for s in SEEDS:
    for tr, te in splits("standard", s):
        trs = set(G["PMID only"][tr]); gp = set(zip(genes[tr], pos[tr]))
        exp.append(dict(
            same_paper=np.mean([G["PMID only"][i] in trs for i in te]),
            same_genepos=np.mean([(genes[i], pos[i]) in gp for i in te]),
        ))
exp = pd.DataFrame(exp).mean().to_dict()
# same for paper-grouped
exp2 = []
for s in SEEDS:
    for tr, te in splits("paper+variant (headline)", s):
        trs = set(G["PMID only"][tr]); gp = set(zip(genes[tr], pos[tr]))
        exp2.append(dict(
            same_paper=np.mean([G["PMID only"][i] in trs for i in te]),
            same_genepos=np.mean([(genes[i], pos[i]) in gp for i in te]),
        ))
exp2 = pd.DataFrame(exp2).mean().to_dict()
out["exposure_standard"] = exp
out["exposure_paper"] = exp2

# ---------- E2: split ladder, full features RF ----------
lad = {}
for mode in ["standard", "variant key only", "PMID only", "paper+variant (headline)", "gene+position", "gene"]:
    m, sd = cv_eval(mode, X); lad[mode] = {**m, "sd_macro": sd}
    print("ladder", mode, {k: round(v, 3) for k, v in m.items()}, flush=True)
out["ladder"] = lad

# ---------- E3: feature probes standard vs paper ----------
gene_oh = pd.get_dummies(df["subunit"]).values.astype(float)
posf = pos.reshape(-1, 1)
probes = {
    "gene one-hot only": gene_oh,
    "gene + position": np.hstack([gene_oh, posf]),
    "position only": posf,
    "full 82 feats": X,
}
pr = {}
for name, Xm in probes.items():
    for mode in ["standard", "paper+variant (headline)"]:
        m, sd = cv_eval(mode, Xm); pr[f"{name} | {mode}"] = m
        print("probe", name, mode, round(m["macro"], 3), flush=True)
out["probes"] = pr

# ---------- E4: no-model baselines ----------
def maj_pred(tr, te):
    c = np.bincount(y[tr], minlength=3); return np.full(len(te), c.argmax())
def gene_maj(tr, te):
    p = []
    for i in te:
        idx = tr[genes[tr] == genes[i]]
        p.append(np.bincount(y[idx], minlength=3).argmax() if len(idx) else np.bincount(y[tr], minlength=3).argmax())
    return np.array(p)
def nn_pos(tr, te):
    p = []
    for i in te:
        idx = tr[genes[tr] == genes[i]]
        if len(idx) == 0: p.append(np.bincount(y[tr], minlength=3).argmax()); continue
        d = np.abs(pos[idx] - pos[i]); p.append(y[idx[d.argmin()]])
    return np.array(p)
bl = {}
for nm, fn in [("always majority (LOF)", maj_pred), ("gene majority", gene_maj), ("nearest-position neighbour (same gene)", nn_pos)]:
    for mode in ["standard", "paper+variant (headline)"]:
        m, sd = cv_eval(mode, X, predictor=fn); bl[f"{nm} | {mode}"] = m
        print("base", nm, mode, round(m["macro"], 3), flush=True)
out["baselines"] = bl

# ---------- E5: permutation sanity (pipeline-leak check) ----------
perm = {}
for mode in ["standard", "paper+variant (headline)"]:
    rows = []
    for s in SEEDS:
        rng = np.random.RandomState(100 + s)
        yp_ = rng.permutation(y)
        oof = np.zeros(n, int)
        for tr, te in splits(mode, s):
            m = mk_rf(s).fit(X[tr], yp_[tr]); oof[te] = m.predict(X[te])
        rows.append(scores(yp_, oof))
    perm[mode] = pd.DataFrame(rows).mean().to_dict()
    print("perm", mode, round(perm[mode]["macro"], 3), flush=True)
out["permutation"] = perm

# ---------- E6: paper-fold class balance ----------
fb = []
for s in SEEDS:
    for tr, te in splits("paper+variant (headline)", s):
        c = np.bincount(y[te], minlength=3); fb.append(c)
fb = np.array(fb)
out["paper_fold_test_counts_min_mean_max"] = dict(min=fb.min(0).tolist(), mean=fb.mean(0).round(1).tolist(), max=fb.max(0).tolist())

json.dump(out, open(OUTD + r"\diag_out.json", "w"), indent=1, default=float)
print("DONE")
