"""Fetch PMC website HTML for candidate papers whose efetch XML has no <body> (data_hunt/_nobody.txt). Resumable; cache = VEP Nachr2/data/raw/literature/html.  python -I -X utf8 data_hunt/fetch_html.py"""
import time, requests
from pathlib import Path
HERE = Path(__file__).resolve().parent; H = HERE.parent / "VEP Nachr2/data/raw/literature/html"; H.mkdir(exist_ok=True)
ids = [l.strip() for l in (HERE / "_nobody.txt").read_text().splitlines() if l.strip()]
ses = requests.Session(); ses.headers["User-Agent"] = "Mozilla/5.0 (research script)"
n = ok = 0
for pmc in ids:
    f = H / f"{pmc}.html"
    if f.exists() and f.stat().st_size > 5000: ok += 1; continue
    num = pmc if pmc.startswith("PMC") else "PMC" + pmc
    for t in range(3):
        try:
            r = ses.get(f"https://pmc.ncbi.nlm.nih.gov/articles/{num}/", timeout=60)
            if r.status_code == 200 and len(r.text) > 5000: f.write_text(r.text, encoding="utf-8"); ok += 1; break
            if r.status_code in (403, 429): time.sleep(20)
        except Exception: time.sleep(5)
        time.sleep(2)
    n += 1
    if n % 25 == 0: print(n, "/", len(ids), "ok", ok, flush=True)
    time.sleep(0.7)
print("done", n, ok)
