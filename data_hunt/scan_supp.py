"""Scan downloaded supplementary files (data_hunt/supp/<PMCID>/) for point-mutation tokens (A123B) and rank them: spreadsheets are read sheet by sheet (header + first rows kept),
docx/pdf as text.  Output supp_scan.csv (one row per file/sheet).   python -X utf8 data_hunt/scan_supp.py"""
import re, sys, zipfile, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent; SUPP = HERE / "supp"
TOK = re.compile(r"(?<![A-Za-z0-9])([ACDEFGHIKLMNPQRSTVWY])\s?(\d{1,3})\s?([ACDEFGHIKLMNPQRSTVWY])(?![A-Za-z0-9])")
rows = []
for d in sorted(SUPP.iterdir()):
    if not d.is_dir(): continue
    for f in sorted(d.rglob("*")):
        if not f.is_file(): continue
        ext = f.suffix.lower(); texts = []
        try:
            if ext in (".xlsx", ".xls", ".xlsm"):
                for sh, df in pd.read_excel(f, sheet_name=None, header=None, dtype=str).items(): texts.append((sh, df.fillna("").astype(str).agg(" | ".join, axis=1).tolist()))
            elif ext in (".csv", ".tsv", ".txt"): texts.append(("", f.read_text(encoding="utf-8", errors="ignore").splitlines()))
            elif ext == ".docx":
                x = zipfile.ZipFile(f).read("word/document.xml").decode("utf-8"); t = re.sub(r"</w:p>", "\n", x); t = re.sub(r"<[^>]+>", " ", t); texts.append(("", [re.sub(r"\s+", " ", l) for l in t.split("\n")]))
            elif ext == ".pdf":
                from pypdf import PdfReader
                rd = PdfReader(str(f)); texts.append(("", "\n".join((p.extract_text() or "") for p in rd.pages[:40]).splitlines()))
            else: continue
        except Exception as e:
            rows.append(dict(pmcid=d.name, file=f.name, sheet="", n_lines=0, n_tokens=0, sample=f"ERR {str(e)[:60]}")); continue
        for sh, lines in texts:
            toks = {"".join(m.groups()) for l in lines for m in TOK.finditer(l)}
            rows.append(dict(pmcid=d.name, file=f.name, sheet=sh, n_lines=len(lines), n_tokens=len(toks), sample=" // ".join(l[:90] for l in lines[:3])))
out = pd.DataFrame(rows).sort_values("n_tokens", ascending=False); out.to_csv(HERE / "supp_scan.csv", index=False)
print(len(out), "files/sheets;", int((out.n_tokens >= 5).sum()), "with >=5 tokens"); print(out.head(25).to_string(index=False, max_colwidth=80))
