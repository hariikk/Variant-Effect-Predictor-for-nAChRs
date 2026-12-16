# -*- coding: utf-8 -*-
"""Extract single-point-mutant rows with a reported fold-change of the gating equilibrium constant (mut/wt) from Europe PMC OA tables.
Label rule (explicit, recorded per row as label_basis): fold >= 3 -> GOF ; fold <= 1/3 -> LOF ; 0.67 <= fold <= 1.5 -> No net effect ;
anything in the grey zones (1/3-0.67, 1.5-3) is EXCLUDED (label None) so that only unambiguous rows are kept.
Output: data_curation/raw/new_candidates_gating.csv   python scripts/curate_gating_tables.py"""
import re, sys, time, json, pathlib, requests
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pandas as pd
from xml.etree import ElementTree as ET
sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parent.parent
XMLD = ROOT / "data/raw/literature/xml"; XMLD.mkdir(parents=True, exist_ok=True)
GENE = {"α": "CHRNA1", "β": "CHRNB1", "δ": "CHRND", "ε": "CHRNE", "ɛ": "CHRNE", "γ": "CHRNG"}
TOK = re.compile(r"^([αβγδεɛ]|alpha |beta |gamma |delta |epsilon )?\s?([A-Z])(\d{1,3})([A-Z])$")
# pmcid -> (pmid, species, default subunit greek, table ids to use)
SKIP = {("PMC2151656", "tbl2")}   # table lists fold-DECREASES of literature mutants from other papers (opposite sign convention) -> never parse
SPECS = {
  "PMC2151659": ("18040058", "Mouse", "α", None), "PMC2151658": ("18040057", "Mouse", "α", None), "PMC2151656": ("18040059", "Mouse", "α", None), "PMC6445574": ("30635369", "Human", "α", None),
}
from _pmc import fetch_pmc_xml as fetch
def txt(e): return re.sub(r"\s+", " ", "".join(e.itertext())).strip()
def num(s):
    s = s.replace(",", "").replace("\u2212", "-").replace("×", "x"); m = re.match(r"^\s*([0-9.]+)(?:\s*x\s*10\s*[-]?\s*(\d+))?", s)
    if not m: return None
    v = float(m.group(1)); return v if not m.group(2) else v * 10 ** (-int(m.group(2)))
def meta(pmid):
    r = requests.get("https://www.ebi.ac.uk/europepmc/webservices/rest/search", params={"query": f"EXT_ID:{pmid} AND SRC:MED", "format": "json", "resultType": "lite"}, timeout=90).json()["resultList"]["result"][0]
    return r.get("doi"), r.get("title"), r.get("pubYear")
rows = []
for pmc, (pmid, sp, dsub, tids) in SPECS.items():
    root = ET.fromstring(fetch(pmc)); doi, title, yr = meta(pmid); print(f"\n## {pmc} {pmid} {title[:80]}")
    for tw in root.iter("table-wrap"):
        trs = [[txt(c) for c in tr if c.tag in ("td", "th")] for tr in tw.iter("tr")]
        hdr = [r for r in trs[:5] if r and not TOK.match(r[0])]; hj = " ".join(" ".join(h) for h in hdr)
        col = None
        for r in hdr[::-1]:
            for j, c in enumerate(r):
                if re.search(r"(fold[- ]change|Normalized Keq|mut/wt|Observed|E2\s?mut)", c, re.I): col = j
        if col is None and re.search(r"(fold[- ]change|Normalized Keq|E2\s?mut)", hj, re.I):
            for r in hdr:
                for j, c in enumerate(r):
                    if re.search(r"(fold|Normalized)", c, re.I): col = j
        if col is None: continue
        for r in trs:
            if not r: continue
            m = TOK.match(r[0].replace("\u2212", "-").strip())
            if not m or len(r) <= col: continue
            fold = num(r[col]);
            if fold is None: continue
            greek = (m.group(1) or "").strip()[:1] if m.group(1) and m.group(1)[0] in "αβγδεɛ" else {"a": "α", "b": "β", "g": "γ", "d": "δ", "e": "ε"}.get((m.group(1) or "").strip()[:1].lower(), dsub)
            if (pmc, tw.get("id")) in SKIP: continue
            lab = "GOF" if fold >= 3 else ("LOF" if fold <= 1 / 3 else ("No net effect" if 0.67 <= fold <= 1.5 else None))
            rows.append(dict(species=sp, gene=GENE[greek], native_pos=int(m.group(3)), wt=m.group(2), mt=m.group(4), effect=lab, label_basis="keq_fold_threshold(>=3 GOF,<=1/3 LOF,0.67-1.5 NNE)", fold_keq=fold,
                             evidence=f"{pmc} {tw.get('id')}: " + " | ".join(r)[:200], technique="Single-channel recording (kinetic analysis)" + (" [human adult AChR]" if sp == "Human" else ""), pmid=pmid, doi=doi, year=yr, source_table=tw.get("id")))
d = pd.DataFrame(rows)
d["is_ach"] = d.evidence.str.contains(r"\| ACh")
d = d.sort_values(["is_ach", "source_table"], ascending=[False, True]).drop_duplicates(["pmid", "gene", "native_pos", "wt", "mt"], keep="first")
grey = d[d.effect.isna()]; print("grey-zone rows excluded:", len(grey)); d = d[d.effect.notna()]
print(len(d)); print(d.groupby(["pmid", "effect"]).size().unstack(fill_value=0))
d.to_csv(ROOT / "data/raw/new_literature/candidates_gating.csv", index=False)
