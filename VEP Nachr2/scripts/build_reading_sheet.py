"""Reading aid for the 17 tier-A candidate papers: pulls Europe PMC full text (open access) or abstract, lists every sentence that
contains a protein substitution AND a functional/effect keyword, so a human can label GOF/LOF/NNE quickly. NOT an extraction -
nothing here is added to the training data. Output: results/discovery/reading_sheet_tierA.xlsx (clickable PMID/DOI)."""
import re, sys, time, json, html
from pathlib import Path
import urllib.request
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "results/discovery/candidate_papers_scored.csv"); d = d[d.tier.fillna("").str.startswith("A")]
AA3 = "Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val"
SUB = re.compile(rf"\b(?:p\.)?(?:[ACDEFGHIKLMNPQRSTVWY]\d{{1,3}}[ACDEFGHIKLMNPQRSTVWY]|(?:{AA3})\d{{1,3}}(?:{AA3}))\b")
KEY = re.compile(r"gain|loss|reduc|increas|decreas|enhanc|abolish|no (?:significant )?(?:effect|change|difference)|similar to|unchanged|wild[- ]type|current|EC50|potenc|desensiti|slow|fast|efficac|dominant|pathogenic|benign", re.I)
def get(url):
    with urllib.request.urlopen(url, timeout=60) as r: return r.read().decode("utf-8", "ignore")
rows = []
for r in d.itertuples():
    text, src = "", "abstract"
    if isinstance(r.pmcid, str) and r.pmcid.startswith("PMC"):
        try:
            x = get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{r.pmcid}/fullTextXML")
            x = re.sub(r"<(table-wrap|xref|sup|sub)[^>]*>.*?</\1>", " ", x, flags=re.S); text = html.unescape(re.sub(r"<[^>]+>", " ", x)); src = "full text (PMC OA)"
        except Exception as e:
            text = ""
    if not text:
        try:
            x = json.loads(get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:{r.pmid}%20AND%20SRC:MED&resultType=core&format=json"))
            text = x["resultList"]["result"][0].get("abstractText", "")
        except Exception: text = ""
        text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    sents = [s.strip() for s in re.split(r"(?<=[.;])\s+", re.sub(r"\s+", " ", text))]
    hits = [s for s in sents if SUB.search(s) and KEY.search(s) and 25 < len(s) < 600]
    variants = sorted({m.group(0).replace("p.", "") for s in hits for m in SUB.finditer(s)})
    rows.append(dict(pmid=r.pmid, doi=r.doi, title=r.title, genes=r.genes, source=src, n_variants=len(variants), variants=", ".join(variants), sentences=" || ".join(hits[:40])))
    print(r.pmid, src, len(variants), len(hits), flush=True); time.sleep(0.4)
out = pd.DataFrame(rows).sort_values("n_variants", ascending=False)
p = ROOT / "results/discovery/reading_sheet_tierA.xlsx"
with pd.ExcelWriter(p, engine="openpyxl") as w:
    out.to_excel(w, index=False, sheet_name="tierA")
    ws = w.sheets["tierA"]
    for i, row in enumerate(out.itertuples(), start=2):
        ws.cell(i, 1).hyperlink = f"https://pubmed.ncbi.nlm.nih.gov/{row.pmid}/"; ws.cell(i, 1).style = "Hyperlink"
        if isinstance(row.doi, str): ws.cell(i, 2).hyperlink = f"https://doi.org/{row.doi}"; ws.cell(i, 2).style = "Hyperlink"
    for col, wd in zip("ABCDEFGH", (11, 28, 60, 22, 18, 10, 40, 120)): ws.column_dimensions[col].width = wd
print("saved", p)
