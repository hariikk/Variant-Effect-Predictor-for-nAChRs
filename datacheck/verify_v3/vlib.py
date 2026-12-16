"""Helpers for the v3 audit: JATS/HTML -> text chunks, variant regexes, snippet retrieval."""
import re, html as _html
import xml.etree.ElementTree as ET
from pathlib import Path

AA3 = {"A": "Ala", "R": "Arg", "N": "Asn", "D": "Asp", "C": "Cys", "Q": "Gln", "E": "Glu", "G": "Gly", "H": "His", "I": "Ile", "L": "Leu", "K": "Lys", "M": "Met", "F": "Phe", "P": "Pro", "S": "Ser", "T": "Thr", "W": "Trp", "Y": "Tyr", "V": "Val"}
ARROW = r"\s?(?:→|->|>|‐>|-|–|to|/)?\s?"


def _txt(el):
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def _table_chunks(el, chunks):
    cap = el.find("caption"); cap_t = _txt(cap) if cap is not None else ""
    for tr in el.iter("tr"):
        row = " | ".join(_txt(c) for c in tr if c.tag in ("td", "th"))
        if row.strip(" |"): chunks.append((cap_t[:80] + " :: " if cap_t else "") + row)
    fn = " ".join(_txt(f) for f in el.iter("table-wrap-foot"))
    if fn: chunks.append("TABLE FOOTNOTE: " + fn)


def jats_chunks(xml: str):
    """Return (title, abstract, chunks[list of str]) from a PMC efetch JATS document. Table rows become ' | '-joined chunks prefixed by the table caption."""
    xml = re.sub(r"<!DOCTYPE[^>]*>", "", xml)
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return "", "", []
    title = ""
    t = root.find(".//article-title")
    if t is not None: title = _txt(t)
    abstract = " ".join(_txt(a) for a in root.findall(".//abstract"))
    chunks = []; done = set()
    body = root.find(".//body")
    if body is not None:
        for el in body.iter():
            if el.tag == "p":
                s = _txt(el)
                if s: chunks.append(s)
            elif el.tag == "table-wrap":
                done.add(id(el)); _table_chunks(el, chunks)
    for el in root.iter("table-wrap"):          # 2026-12-14 fix: PMC XML often keeps tables in <floats-group> OUTSIDE <body>; they were silently skipped before
        if id(el) not in done: _table_chunks(el, chunks)
    # supplementary / figure captions
    for cap in root.iter("caption"):
        s = _txt(cap)
        if s and len(s) > 30: chunks.append("CAPTION: " + s)
    return title, abstract, chunks


def html_chunks(htm: str):
    htm = re.sub(r"(?is)<(script|style).*?</\1>", " ", htm)
    htm = re.sub(r"(?i)</(p|tr|div|li|h\d)>", "\n", htm)
    htm = re.sub(r"(?i)</t[dh]>", " | ", htm)
    txt = _html.unescape(re.sub(r"<[^>]+>", " ", htm))
    chunks = [re.sub(r"\s+", " ", c).strip() for c in txt.split("\n")]
    return "", "", [c for c in chunks if len(c) > 25]


def variant_regexes(wt, pos, mt):
    """Compiled patterns for one reported variant (wt/mt one-letter, pos int)."""
    w3, m3 = AA3[wt], AA3[mt]
    p = str(int(pos))
    pats = [
        rf"(?<![A-Za-z]){wt}\s?-?{p}\s?-?{ARROW}{mt}(?![A-Za-z]|\d)",
        rf"(?<![A-Za-z]){w3}\s?-?{p}\s?-?{ARROW}{m3}(?![a-z])",
        rf"(?<![A-Za-z]){w3.upper()}\s?-?{p}\s?-?{ARROW}{m3.upper()}(?![A-Z])",
    ]
    return [re.compile(x) for x in pats]


def pos_mention(wt, pos):
    w3 = AA3[wt]; p = str(int(pos))
    return re.compile(rf"(?<![A-Za-z])(?:{wt}|{w3}|{w3.upper()})\s?-?{p}(?!\d)")


def find_variant(chunks, wt, mt, positions):
    """positions: iterable of candidate ints (reported first). Returns (how, pos_used, [chunk idx])."""
    seen = []
    for p in positions:
        if p is None or p in seen: continue
        seen.append(p)
        rx = variant_regexes(wt, p, mt)
        idx = [i for i, c in enumerate(chunks) if any(r.search(c) for r in rx)]
        if idx: return "variant", p, idx
    for p in seen:
        rx = pos_mention(wt, p)
        idx = [i for i, c in enumerate(chunks) if rx.search(c)]
        if idx: return "position_only", p, idx
    return "none", None, []


_LIT = Path(__file__).resolve().parents[2] / "VEP Nachr2/data/raw/literature"


def load_chunks(pmcid: str):
    """(title, abstract, chunks, source) for a PMC id: efetch XML if it has a body, else the PMC website HTML (data/raw/literature/html)."""
    x = _LIT / "xml" / f"{pmcid}.xml"
    if x.exists():
        s = x.read_text(encoding="utf-8", errors="ignore")
        if "<body" in s:
            t, a, ch = jats_chunks(s)
            if ch: return t, a, ch, "xml"
        title = ""; m = re.search(r"<article-title[^>]*>(.*?)</article-title>", s, re.S)
        if m: title = re.sub(r"<[^>]+>", "", m.group(1))
        abs_ = " ".join(re.sub(r"<[^>]+>", " ", a) for a in re.findall(r"<abstract.*?</abstract>", s, re.S))
    else:
        title, abs_ = "", ""
    h = _LIT / "html" / f"{pmcid}.html"
    if h.exists() and h.stat().st_size > 5000:
        htm = h.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"<main.*?</main>", htm, re.S); htm = m.group(0) if m else htm
        _, _, ch = html_chunks(htm)
        if not title:
            t = re.search(r"<title>(.*?)</title>", h.read_text(encoding="utf-8", errors="ignore"), re.S); title = re.sub(r"\s+", " ", _html.unescape(t.group(1))) if t else ""
        return title, abs_, ch, "html"
    return title, abs_, [], "none"
