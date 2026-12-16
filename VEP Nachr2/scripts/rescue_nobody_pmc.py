# -*- coding: utf-8 -*-
"""Papers whose NCBI efetch XML has no <body> (front matter only) were invisible to the earlier table scans. Fetch their PMC HTML and look for mutant tables.   python scripts/rescue_nobody_pmc.py"""
import pathlib, re, time, html, json, requests, sys
sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parent.parent; X = ROOT / "data/raw/literature/xml"; H = ROOT / "data/raw/literature/html"; H.mkdir(exist_ok=True)
ids = []
for f in X.glob("*.xml"):
    s = f.read_text(encoding="utf-8", errors="ignore")
    if "<body" not in s: ids.append(f.stem)
MUT = re.compile(r"(?<![A-Za-z0-9])[αβγδεɛ]?\s?[ACDEFGHIKLMNPQRSTVWY]\d{1,3}[ACDEFGHIKLMNPQRSTVWY](?![A-Za-z0-9])")
rows = []
for i, pmc in enumerate(sorted(ids)):
    f = H / f"{pmc}.html"
    if not f.exists():
        try:
            r = requests.get(f"https://pmc.ncbi.nlm.nih.gov/articles/{pmc}/", headers={"User-Agent": "Mozilla/5.0 (research script)"}, timeout=60)
            f.write_text(r.text if r.status_code == 200 else "", encoding="utf-8")
        except Exception as e: f.write_text("", encoding="utf-8")
        time.sleep(0.6)
    t = f.read_text(encoding="utf-8", errors="ignore"); tabs = re.findall(r"<table.*?</table>", t, re.S)
    tt = [html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", x))) for x in tabs]
    nm = [len(MUT.findall(x)) for x in tt]
    title = re.search(r"<title>(.*?)</title>", t, re.S); title = re.sub(r"\s+", " ", html.unescape(title.group(1)))[:110] if title else ""
    rows.append((pmc, len(t), len(tabs), max(nm) if nm else 0, title))
rows.sort(key=lambda r: -r[3])
print(len(rows), "papers;", sum(1 for r in rows if r[1] > 1000), "with HTML;", sum(1 for r in rows if r[3] >= 5), "with a table holding >=5 mutation tokens")
for r in rows[:40]: print(r)
