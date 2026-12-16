"""For each numbering-unresolved substitution row: list candidate frames and pull context sentences from PMC full text."""
import sys, re, json, pandas as pd, requests, time
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
from normalize_positions import SIGNAL_PEPTIDE_LENGTHS
from vep_nachr2.data.reference import load_reference_sequence
from _pmc import fetch_pmc_xml
v = pd.read_excel("../data_curation/excluded/numbering_resolutions_review.xlsx", sheet_name="unresolved_flag")
v = v[v.note.astype(str).str.contains("needs paper")].copy()
sp = SIGNAL_PEPTIDE_LENGTHS["human"]
def idconv(pmids):
    r = requests.get("https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/", params={"ids": ",".join(pmids), "format": "json", "tool": "vep"}, timeout=60).json()
    return {str(x["pmid"]): x.get("pmcid") for x in r.get("records", []) if "pmid" in x and x.get("pmcid")}
allp = sorted({p.strip() for s in v.PMID.astype(str) for p in s.split(";")})
m = {}
for i in range(0, len(allp), 50): m.update(idconv(allp[i:i+50])); time.sleep(0.4)
out = []
for _, r in v.iterrows():
    g, pos, wt, mt = r.gene, int(r.reported_position), r.wt, r.mt
    seq = load_reference_sequence(g); s = sp.get(g, 0)
    cand = {"precursor": pos if 0 < pos <= len(seq) and seq[pos-1] == wt else None,
            "mature": pos + s if 0 < pos + s <= len(seq) and seq[pos+s-1] == wt else None}
    win = [q for q in range(pos-5, pos+41) if 1 <= q <= len(seq) and seq[q-1] == wt]
    cand["window"] = win
    pm = [p.strip() for p in str(r.PMID).split(";")]
    ctx = []
    for p in pm:
        pmc = m.get(p)
        if not pmc: ctx.append((p, "NO_PMC")); continue
        x = fetch_pmc_xml(pmc)
        if not x: ctx.append((p, "FETCH_FAIL")); continue
        t = re.sub(r"<[^>]+>", " ", x); t = re.sub(r"\s+", " ", t)
        hits = [h.group(0) for h in re.finditer(r"[^.]{0,200}\b%s\s?%d\s?%s\b[^.]{0,200}\." % (wt, pos, mt), t)][:3]
        ctx.append((p, pmc, hits))
    out.append(dict(gene=g, pos=pos, wt=wt, mt=mt, eff=r.Effect, cand=cand, sp=s, ctx=ctx))
json.dump(out, open("results/numbering/ambig_scan.json", "w"), indent=1, default=str)
for o in out:
    print(f"\n=== {o['gene']} {o['wt']}{o['pos']}{o['mt']} {o['eff']} sp={o['sp']} cand={o['cand']}")
    for c in o["ctx"]:
        print("  ", c[0], c[1] if len(c) > 1 else "", (c[2][:2] if len(c) > 2 else ""))
