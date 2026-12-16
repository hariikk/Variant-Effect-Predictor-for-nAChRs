import re, html, sys, pathlib
sys.stdout.reconfigure(encoding="utf-8")
def dump(pmc, maxrows=45, only=None):
    t = pathlib.Path(f"data/raw/literature/html/{pmc}.html").read_text(encoding="utf-8", errors="ignore")
    for k, m in enumerate(re.finditer(r"(?:<div class=\"table-wrap[^>]*>.*?)?<table.*?</table>", t, re.S)):
        tb = m.group(0)
        if only is not None and k not in only: continue
        cap = re.search(r"<caption.*?</caption>", tb, re.S); 
        print(f"--- {pmc} table#{k}", html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", cap.group(0))))[:200] if cap else "")
        for tr in re.findall(r"<tr.*?</tr>", tb, re.S)[:maxrows]:
            print("  " + " | ".join(html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c))).strip() for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, re.S)))
if __name__ == "__main__":
    dump(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 45)
