# -*- coding: utf-8 -*-
"""Text audit of the ORIGINAL curated labels: for every row whose source paper is open access, find the sentences that mention the mutation (one- or three-letter code, position as reported)
and look for direction cues. Flags rows where the cues contradict the stored label. Heuristic - every flag is read by hand.   python scripts/audit_labels_text.py"""
import sys, re, json, time, pandas as pd, requests
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "scripts")); sys.stdout.reconfigure(encoding="utf-8")
from _pmc import fetch_pmc_xml
THREE = {"A":"Ala","R":"Arg","N":"Asn","D":"Asp","C":"Cys","Q":"Gln","E":"Glu","G":"Gly","H":"His","I":"Ile","L":"Leu","K":"Lys","M":"Met","F":"Phe","P":"Pro","S":"Ser","T":"Thr","W":"Trp","Y":"Tyr","V":"Val"}
d = pd.read_excel(ROOT / "data/raw/final_mapped.xlsx", sheet_name="unique_variants")
d = d[d["Modification type"] == "Substitution"].copy()
pm = sorted({t.strip() for s in d["Reference(PMID)"].astype(str) for t in s.split(";") if t.strip().isdigit()})
cache = ROOT / "results/discovery/audit_pmc_map.json"; mp = json.loads(cache.read_text()) if cache.exists() else {}
todo = [p for p in pm if p not in mp]
for i in range(0, len(todo), 100):
    r = requests.get("https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/", params={"ids": ",".join(todo[i:i+100]), "format": "json", "tool": "vep"}, timeout=90).json()
    for x in r.get("records", []): mp[str(x.get("pmid"))] = x.get("pmcid")
    for p in todo[i:i+100]: mp.setdefault(p, None)
    time.sleep(0.5)
cache.write_text(json.dumps(mp)); print(len(pm), "PMIDs;", sum(1 for p in pm if mp.get(p)), "in PMC")
NNE = re.compile(r"no (?:significant |detectable |substantial |apparent )?(?:effect|change|difference|alteration)|little (?:or no )?effect|(?:did|does|do) not (?:significantly |substantially )?(?:alter|affect|change|differ)|similar to (?:that of )?(?:the )?(?:wild|WT)|indistinguishable|not significantly (?:different|altered|changed)|wild[- ]type[- ]like|comparable to (?:the )?(?:wild|WT)|unaltered|unchanged|normal", re.I)
LOF = re.compile(r"loss[- ]of[- ]function|reduc|decreas|impair|abolish|no (?:detectable |measurable |significant )?(?:current|response)s?|non-?functional|did not express|fail(?:ed|s)? to|lower|slower opening|fast[- ]channel|rightward|diminish|attenuat", re.I)
GOF = re.compile(r"gain[- ]of[- ]function|increas|enhanc|potentiat|slow(?:er|ed)? desensiti|hypersensitiv|leftward|prolong|slow[- ]channel|higher|constitutive|spontaneous", re.I)
texts = {}
def text_of(pmid):
    pmc = mp.get(pmid)
    if not pmc: return ""
    if pmc not in texts:
        x = fetch_pmc_xml(pmc); body = re.sub(r"<xref.*?</xref>", " ", x); t = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", body)); texts[pmc] = t if len(t) > 20000 else ""
    return texts[pmc]
out = []
for _, r in d.iterrows():
    wt, mt, pos = r["Initial AA"], r["New AA"], str(r["original_position"]).replace(".0", "")
    if wt not in THREE or mt not in THREE or not pos.isdigit(): continue
    tok = re.compile(r"(?<![A-Za-z0-9])(?:[αβγδεɛ]|alpha|beta|gamma|delta|epsilon)?\s?(?:%s%s%s|%s[- ]?%s[- ]?%s)(?!\d)" % (wt, pos, mt, THREE[wt], pos, THREE[mt]))
    sents = []
    for p in str(r["Reference(PMID)"]).split(";"):
        t = text_of(p.strip())
        if not t: continue
        for ss in re.split(r"(?<=[.;])\s+(?=[A-Z(])", t):
            if tok.search(ss): sents.append((p.strip(), ss[:400]))
    if not sents: continue
    blob = " ".join(s for _, s in sents); n, l, g = bool(NNE.search(blob)), bool(LOF.search(blob)), bool(GOF.search(blob))
    lab = r["Effect"]; flag = ""
    if lab in ("LOF", "GOF") and n and not l and not g: flag = "label LOF/GOF but only no-effect cues"
    elif lab == "No net effect" and (l or g) and not n: flag = "label NNE but only direction cues"
    elif lab == "LOF" and g and not l and not n: flag = "label LOF but only GOF cues"
    elif lab == "GOF" and l and not g and not n: flag = "label GOF but only LOF cues"
    out.append(dict(species=r["Species"], gene=r["nAChR subunit"], reported=f"{wt}{pos}{mt}", label=lab, pmid=r["Reference(PMID)"], n_sent=len(sents), cues=f"NNE={int(n)} LOF={int(l)} GOF={int(g)}", flag=flag, sentences=" || ".join(f"[{p}] {s}" for p, s in sents[:3])))
o = pd.DataFrame(out); o.to_csv(ROOT / "results/label_text_audit.csv", index=False)
print(len(o), "rows with text evidence;", int((o.flag != "").sum()), "flagged"); print(o[o.flag != ""].flag.value_counts())
