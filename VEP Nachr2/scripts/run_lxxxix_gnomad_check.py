"""Run LXXXIX: external sanity check. A fixed ExtraTrees (with and without the positional encoding) trained on the whole v3 table scores gnomAD missense variants that are NOT in the table:
common (AF >= 1e-4), uncommon (1e-5 <= AF < 1e-4) and a random sample of singletons (AC = 1). If the model has learned anything about functional tolerance, P(No net effect) should be higher for common variants.
Not a validation of GOF/LOF direction.   python scripts/run_lxxxix_gnomad_check.py"""
import json
from exp_common_plus import *
from run_family_and_go import full_features
df, X, y, is_new = load_plus('plus3'); gene = df.subunit.values; pos = df.position.values.astype(float)
g = pd.read_csv(ROOT / "data/raw/gnomad/gnomad_r4_missense.csv") if False else None
import pandas as pd
g = pd.read_csv(ROOT / "data/raw/gnomad/gnomad_r4_missense.csv"); g = g[g.wt_match].copy()
have = set(zip(df.subunit, df.position.astype(int), df.wildtype_aa, df.variant_aa)); g = g[[(a, int(b), c, d) not in have for a, b, c, d in zip(g.gene, g.pos, g.wt, g.mt)]]
common = g[g.af >= 1e-4]; unc = g[(g.af >= 1e-5) & (g.af < 1e-4)]; single = g[g.ac == 1].sample(1500, random_state=0)
sets = {"common (AF>=1e-4)": common, "uncommon (1e-5..1e-4)": unc.sample(min(1200, len(unc)), random_state=0), "singletons (AC=1, sample)": single}
def featurize(s):
    t = df.iloc[np.zeros(len(s), int)].copy().reset_index(drop=True)
    t["species"] = "human"; t["subunit"] = s.gene.values; t["position"] = s.pos.values; t["wildtype_aa"] = s.wt.values; t["variant_aa"] = s.mt.values; t["effect"] = "No net effect"
    t["technique"] = np.nan; t["pathology"] = np.nan; t["pmid"] = "gnomAD"; t["doi"] = np.nan; t["entry_by"] = "gnomad"; t["original_position"] = s.pos.values; t["mapping_status"] = "precursor"
    return full_features(t)
F = {k: featurize(v) for k, v in sets.items()}
def enc_q(qg, qp, ti, alpha=3.0):
    prior = np.bincount(y[ti], minlength=3) / len(ti); Y = np.stack([(y[ti] == c) for c in range(3)], 0)
    S = qg[:, None] == gene[ti][None, :]; d = np.abs(qp[:, None] - pos[ti][None, :]); D = S & (d <= 5)
    cnt = np.stack([(D & Y[c][None, :]).sum(1) for c in range(3)], 1).astype(float); nn = cnt.sum(1, keepdims=True)
    out = [(cnt + alpha * prior) / (nn + alpha), np.log1p(nn)]
    for c in range(3): out.append(np.minimum(np.where(S & Y[c][None, :], d, np.inf).min(1), 50)[:, None])
    return np.hstack(out)
def enc_t(ti, alpha=3.0):
    prior = np.bincount(y[ti], minlength=3) / len(ti); Y = np.stack([(y[ti] == c) for c in range(3)], 0)
    S = (gene[ti][:, None] == gene[ti][None, :]) & ~np.eye(len(ti), dtype=bool); d = np.abs(pos[ti][:, None] - pos[ti][None, :]); D = S & (d <= 5)
    cnt = np.stack([(D & Y[c][None, :]).sum(1) for c in range(3)], 1).astype(float); nn = cnt.sum(1, keepdims=True)
    out = [(cnt + alpha * prior) / (nn + alpha), np.log1p(nn)]
    for c in range(3): out.append(np.minimum(np.where(S & Y[c][None, :], d, np.inf).min(1), 50)[:, None])
    return np.hstack(out)
ti = np.arange(len(df)); res = {}
for tag in ("base", "enc"):
    Ps = []
    for s in range(5):
        Xtr = np.hstack([X, enc_t(ti)]) if tag == "enc" else X; m = MODELS["ET"](s, 10).fit(Xtr, y); 
        Ps.append({k: m.predict_proba(np.hstack([F[k], enc_q(sets[k].gene.values, sets[k].pos.values.astype(float), ti)]) if tag == "enc" else F[k]) for k in sets})
    for k in sets:
        P = np.mean([p[k] for p in Ps], 0); res[f"{tag}|{k}"] = dict(n=len(P), mean=P.mean(0).tolist(), share_pred=np.bincount(P.argmax(1), minlength=3).tolist())
        print(tag, k, len(P), "mean P(LOF,NNE,GOF)", np.round(P.mean(0), 3), "predicted share", np.round(np.bincount(P.argmax(1), minlength=3) / len(P), 3), flush=True)
(RESULTS_DIR / "gnomad_check.json").write_text(json.dumps(res))
