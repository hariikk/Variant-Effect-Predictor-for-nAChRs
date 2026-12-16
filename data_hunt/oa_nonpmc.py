"""Open-access full texts OUTSIDE PMC for the nicotinic-mutation papers that were only screened by abstract (no PMCID).
Source of the OA link: Semantic Scholar Graph API 'openAccessPdf' (no key, no personal data sent: only the DOI). Downloads the PDF (<=15 MB), extracts text with pypdf,
counts point-mutation tokens in functional context.  Resumable.  Output: data_hunt/oa_nonpmc_results.csv, PDFs in data_hunt/pdfs/ (git-ignored by size, not required).
python -X utf8 data_hunt/oa_nonpmc.py [--limit N]"""
import sys, re, time, json, argparse, io
from pathlib import Path
import pandas as pd, requests
HERE = Path(__file__).resolve().parent; PDF = HERE / "pdfs"; PDF.mkdir(exist_ok=True); OUT = HERE / "oa_nonpmc_results.csv"
UA = {"User-Agent": "vep-nachr-hunt/0.1 (academic literature screening)"}
TOK = re.compile(r"(?<![A-Za-z0-9])([ACDEFGHIKLMNPQRSTVWY])(\d{1,3})([ACDEFGHIKLMNPQRSTVWY])(?![A-Za-z0-9])")
CTX = re.compile(r"EC50|current|mutant|mutation|response|potency|open|gating|activation|desensiti|efficacy", re.I)
ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
c = pd.read_csv(HERE / "candidates_pubmed.csv", dtype=str).fillna(""); h = pd.read_csv(HERE / "hunt_log.csv", dtype=str)
ab = set(h[h.status == "screened_abstract_only"].pmid)
x = c[c.pmid.isin(ab) & (c.doi != "")].copy()
mut = re.compile(r"mutant|mutation|mutagen|substitut|residue|alanine|cysteine|point mut|variant", re.I); nic = re.compile(r"nicotin|nAChR|acetylcholine receptor|alpha ?[0-9]|CHRN|α[0-9]", re.I)
rev = re.compile(r"review|perspective|commentary|editorial|association|polymorphism|case report|patient", re.I)
x = x[x.title.apply(lambda t: bool(mut.search(t)) and bool(nic.search(t)) and not rev.search(t))]
done = set(pd.read_csv(OUT, dtype=str).pmid) if OUT.exists() else set()
todo = [r for r in x.itertuples() if r.pmid not in done]
if a.limit: todo = todo[:a.limit]
print(len(x), "candidates;", len(todo), "to do", flush=True)
rows = []
for n, r in enumerate(todo):
    rec = dict(pmid=r.pmid, doi=r.doi, year=r.year, title=r.title[:140], oa_url="", status="", n_tokens=0, tokens="")
    try:
        j = requests.get(f"https://api.semanticscholar.org/graph/v1/paper/DOI:{r.doi}", params={"fields": "openAccessPdf"}, headers=UA, timeout=30)
        if j.status_code == 429: time.sleep(20); j = requests.get(f"https://api.semanticscholar.org/graph/v1/paper/DOI:{r.doi}", params={"fields": "openAccessPdf"}, headers=UA, timeout=30)
        u = ((j.json() or {}).get("openAccessPdf") or {}).get("url", "") if j.status_code == 200 else ""
        rec["oa_url"] = u
        if not u: rec["status"] = "no_oa_link"
        else:
            d = requests.get(u, headers=UA, timeout=60, stream=True); buf = d.raw.read(15_000_000, decode_content=True) if d.status_code == 200 else b""
            if buf[:5] == b"%PDF-":
                (PDF / f"{r.pmid}.pdf").write_bytes(buf)
                from pypdf import PdfReader
                rd = PdfReader(io.BytesIO(buf)); txt = "\n".join((p.extract_text() or "") for p in rd.pages[:25])
                toks = sorted({"".join(m.groups()) for m in TOK.finditer(txt) if CTX.search(txt[max(0, m.start() - 200):m.end() + 200])})
                rec.update(status="pdf_ok", n_tokens=len(toks), tokens=" ".join(toks[:60]))
            else: rec["status"] = f"not_pdf(http {d.status_code})"
    except Exception as e: rec["status"] = "error:" + str(e)[:60]
    rows.append(rec)
    if n % 20 == 0 or n == len(todo) - 1:
        pd.concat([pd.read_csv(OUT, dtype=str) if OUT.exists() else pd.DataFrame(), pd.DataFrame(rows)], ignore_index=True).to_csv(OUT, index=False); rows = []
        print(f"[{n+1}/{len(todo)}]", flush=True)
    time.sleep(1.2)
