"""Shared PMC full-text fetch: NCBI efetch (fast, 3 req/s) with disk cache; returns JATS XML text or ''."""
import time, pathlib, threading, requests
XMLD = pathlib.Path(__file__).resolve().parent.parent / "data/raw/literature/xml"; XMLD.mkdir(parents=True, exist_ok=True)
_lock = threading.Lock(); _last = [0.0]
def fetch_pmc_xml(pmc: str, tries: int = 4) -> str:
    f = XMLD / f"{pmc}.xml"
    if f.exists():
        s = f.read_text(encoding="utf-8")
        if "<article" in s[:3000]: return s
    num = pmc.replace("PMC", "")
    for t in range(tries):
        with _lock:
            dt = time.time() - _last[0]
            if dt < 0.4: time.sleep(0.4 - dt)
            _last[0] = time.time()
        try:
            r = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi", params={"db": "pmc", "id": num, "retmode": "xml"}, timeout=60)
            if "<article" in r.text[:3000]:
                f.write_text(r.text, encoding="utf-8"); return r.text
        except Exception:
            pass
        time.sleep(3 * (t + 1))
    return ""
