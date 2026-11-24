"""
build_bib.py — build a gene-grouped BibTeX library for the nAChR data.

Each paper appears ONCE, and its `groups` field lists every gene it has a
mutation for. In JabRef this creates one group per gene; a paper with mutations
in CHRNA4 and CHRNB2 appears under both groups without being duplicated.

Metadata comes from Crossref. Entries already present in the hand-curated
`nachr mutations.bib` are reused verbatim (so existing citation keys keep
working in LaTeX); only their `groups` field is updated.

Usage:
    python data_curation/build_bib.py
    python data_curation/build_bib.py --no-fetch     # use cache only

Outputs:
    data_curation/references/nachr_mutations_by_gene.bib
    data_curation/references/crossref_cache.json
    data_curation/references/bib_report.csv
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

CURATION = Path(__file__).resolve().parent
REPO = CURATION.parent
RAW_XLSX = CURATION / "raw" / "combined_raw_deduplicated.xlsx"
OLD_BIB = REPO / "nachr mutations.bib"
OUT_DIR = CURATION / "references"
CACHE = OUT_DIR / "crossref_cache.json"

GENES = [
    "CHRNA1", "CHRNA2", "CHRNA3", "CHRNA4", "CHRNA5", "CHRNA6",
    "CHRNA7", "CHRNA9", "CHRNA10",
    "CHRNB1", "CHRNB2", "CHRNB3", "CHRNB4",
    "CHRND", "CHRNE", "CHRNG",
]
GENE_ORDER = {g.lower(): i for i, g in enumerate(GENES)}
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun",
          "jul", "aug", "sep", "oct", "nov", "dec"]
UA = "nAChR-bib-builder/1.0 (non-commercial research data curation)"

# DOI corrections found while building this library.
DOI_FIXES = {
    # data has ...655bb.x; PubMed/Crossref register ...655ba.x
    "10.1111/j.1469-7793.1998.655bb.x": "10.1111/j.1469-7793.1998.655ba.x",
}


# -----------------------------------------------------------------------------
# normalisation
# -----------------------------------------------------------------------------

def norm_doi(value) -> str:
    if pd.isna(value):
        return ""
    s = str(value).strip().lower()
    return re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", s)


def ascii_key(text: str) -> str:
    """Strip accents/punctuation for a citation key."""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^A-Za-z0-9]", "", text)


def brace(text: str) -> str:
    return "{" + str(text).strip() + "}"


# -----------------------------------------------------------------------------
# existing bib parsing (brace-aware, so titles containing {…} are safe)
# -----------------------------------------------------------------------------

def parse_bib(text: str) -> list[dict]:
    entries = []
    i = 0
    n = len(text)
    while True:
        at = text.find("@", i)
        if at == -1:
            break
        m = re.match(r"@(\w+)\s*\{", text[at:])
        if not m:
            i = at + 1
            continue
        etype = m.group(1)
        start = at + m.end()  # after '@Type{'
        j = start
        depth = 1
        while j < n and depth:
            c = text[j]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            j += 1
        body = text[start:j - 1]
        i = j
        # Skip BibTeX directives (@Comment, @String, @Preamble) — in particular
        # the old file's jabref-meta groupstree, which we rebuild ourselves.
        if etype.lower() in ("comment", "string", "preamble"):
            continue
        key, _, fields = body.partition(",")
        doi = re.search(r"\bdoi\s*=\s*\{([^}]*)\}", fields, re.I)
        entries.append({
            "type": etype,
            "key": key.strip(),
            "fields": fields,
            "doi": norm_doi(doi.group(1)) if doi else "",
        })
    return entries


def remove_groups(fields: str) -> str:
    lines = [
        ln for ln in fields.splitlines()
        if not re.match(r"\s*groups\s*=", ln)
    ]
    return "\n".join(lines)


def set_groups(entry: dict, groups: str) -> str:
    fields = remove_groups(entry["fields"]).rstrip()
    fields = fields.rstrip().rstrip(",")
    return f"{fields},\n  groups    = {brace(groups)},\n"


# -----------------------------------------------------------------------------
# DOI -> genes
# -----------------------------------------------------------------------------

def doi_gene_map() -> dict[str, dict]:
    """key → {genes, rows, doi, pmid}. key is the DOI, or 'pmid:NNN' if no DOI."""
    df = pd.read_excel(RAW_XLSX, dtype=object)
    out: dict[str, dict] = {}
    for _, r in df.iterrows():
        gene = str(r.get("nAChR subunit", "")).strip().upper()
        if gene not in GENES:
            continue
        doi = norm_doi(r.get("DOI"))
        doi = DOI_FIXES.get(doi, doi)
        pmid = str(r.get("Reference(PMID)", "")).strip()
        pmid = re.sub(r"\.0$", "", pmid)
        if not pmid.isdigit():
            pmid = ""

        # A PMC URL in the DOI column is not a DOI; fall back to the PMID.
        if "pmc.ncbi" in doi or doi.startswith("http"):
            doi = ""

        key = f"pmid:{pmid}" if (not doi and pmid) else doi
        if not key:
            continue
        rec = out.setdefault(key, {"genes": set(), "rows": 0, "doi": doi, "pmid": pmid})
        rec["genes"].add(gene)
        rec["rows"] += 1
        if not rec["pmid"] and pmid:
            rec["pmid"] = pmid
    return out


# -----------------------------------------------------------------------------
# Crossref
# -----------------------------------------------------------------------------

def fetch_one(doi: str) -> dict:
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    last = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                return json.load(resp)["message"]
        except urllib.error.HTTPError as e:
            last = e
            if e.code == 404:
                break
            time.sleep(1.5 * (attempt + 1))
        except Exception as e:  # network hiccup
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"{doi}: {last}")


def fetch_pubmed(pmid: str) -> dict:
    url = ("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
           f"?db=pubmed&id={pmid}&retmode=json")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.load(resp)["result"][pmid]


def pubmed_to_msg(m: dict) -> dict:
    authors = []
    for a in m.get("authors", []):
        name = a.get("name", "")
        parts = name.rsplit(" ", 1)
        if len(parts) == 2 and 0 < len(parts[1]) <= 3:
            authors.append({"family": parts[0], "given": parts[1]})
        elif name:
            authors.append({"family": name})

    year, month = "", ""
    pubdate = m.get("pubdate", "")
    ym = re.match(r"(\d{4})(?:\s+(\w{3}))?", pubdate)
    if ym:
        year = ym.group(1)
        if ym.group(2):
            name = ym.group(2).lower()
            if name in MONTHS:
                month = MONTHS.index(name) + 1

    return {
        "title": [m.get("title", "")],
        "container-title": [m.get("fulljournalname") or m.get("source", "")],
        "author": authors,
        "issued": {"date-parts": [[year] + ([month] if month else [])]},
        "volume": m.get("volume", ""),
        "issue": m.get("issue", ""),
        "page": m.get("pages", ""),
        "ISSN": [],
        "publisher": "",
    }


def fetch_item(key: str) -> dict:
    if key.startswith("pmid:"):
        return fetch_pubmed(key[5:])
    return fetch_one(key)


def fetch_all(keys: list[str], cache: dict, workers: int = 4) -> dict:
    todo = [k for k in keys if k not in cache]
    if not todo:
        print("Crossref/PubMed: all records cached")
        return cache
    print(f"Fetching metadata for {len(todo)} records ({len(cache)} cached)…")

    def task(d):
        time.sleep(0.15)  # be polite
        return d, fetch_item(d)

    ok = fail = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(task, d): d for d in todo}
        for fut in as_completed(futures):
            d = futures[fut]
            try:
                _, msg = fut.result()
                cache[d] = msg
                ok += 1
            except Exception as e:
                cache[d] = {"__error__": str(e)}
                fail += 1
            if (ok + fail) % 25 == 0:
                print(f"  {ok + fail}/{len(todo)}  (ok={ok}, failed={fail})")
    print(f"Metadata: done (ok={ok}, failed={fail})")
    return cache


def crossref_entry(doi: str, msg: dict, groups: str,
                   extra_lines: list[str] | None = None) -> tuple[str, str]:
    authors = []
    for a in msg.get("author", []):
        fam = a.get("family") or a.get("name") or ""
        given = a.get("given", "")
        authors.append(f"{fam}, {given}".strip(", ") if fam else given)
    author = " and ".join(a for a in authors if a) or "Unknown"

    title = " ".join(msg.get("title") or ["Untitled"]).strip().rstrip(".")
    journal = " ".join(msg.get("container-title") or [""]).strip()
    year = ""
    month = ""
    for field in ("published", "published-print", "published-online", "issued"):
        parts = (msg.get(field) or {}).get("date-parts", [[None]])
        if parts and parts[0] and parts[0][0]:
            year = str(parts[0][0])
            if len(parts[0]) > 1 and parts[0][1]:
                month = MONTHS[int(parts[0][1]) - 1]
            break

    # JabRef-style key: first surname + initials of the rest + year
    fams = [a.get("family", "") for a in msg.get("author", []) if a.get("family")]
    if fams:
        key = ascii_key(fams[0]) + "".join(ascii_key(f)[:1] for f in fams[1:]) + year
    else:
        key = "doi" + ascii_key(doi.replace("/", ""))[:40]

    lines = [
        f"@Article{{{key},",
        f"  author    = {brace(author)},",
    ]
    if journal:
        lines.append(f"  journal   = {brace(journal)},")
    lines += [
        f"  title     = {brace(title)},",
        f"  year      = {brace(year)},",
    ]
    if msg.get("ISSN"):
        lines.append(f"  issn      = {brace(msg['ISSN'][0])},")
    if month:
        lines.append(f"  month     = {month},")
    if msg.get("issue"):
        lines.append(f"  number    = {brace(msg['issue'])},")
    if msg.get("page"):
        lines.append(f"  pages     = {brace(msg['page'].replace('-', '--'))},")
    if msg.get("volume"):
        lines.append(f"  volume    = {brace(msg['volume'])},")
    if doi:
        lines.append(f"  doi       = {brace(doi)},")
    lines.append(f"  groups    = {brace(groups)},")
    if msg.get("publisher"):
        lines.append(f"  publisher = {brace(msg['publisher'])},")
    if extra_lines:
        lines.extend(extra_lines)
    lines.append("}\n")
    return key, "\n".join(lines)


def pubmed_entry(pmid: str, msg: dict, groups: str) -> tuple[str, str]:
    clean = pubmed_to_msg(msg)
    return crossref_entry("", clean, groups, extra_lines=[
        f"  note      = {{PMID: {pmid}}},",
        f"  url       = {{https://pubmed.ncbi.nlm.nih.gov/{pmid}/}},",
    ])


# -----------------------------------------------------------------------------
# main
# -----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fetch", action="store_true", help="use cache only")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    doi_genes = doi_gene_map()
    print(f"{len(doi_genes)} DOIs in the dataset")

    old_entries = []
    if OLD_BIB.exists():
        old_entries = parse_bib(OLD_BIB.read_text(encoding="utf-8"))
    old_by_doi = {e["doi"]: e for e in old_entries if e["doi"]}
    print(f"{len(old_entries)} entries in existing bib ({len(old_by_doi)} with DOI)")

    cache = {}
    if CACHE.exists():
        cache = json.loads(CACHE.read_text(encoding="utf-8"))

    if not args.no_fetch:
        cache = fetch_all(sorted(doi_genes), cache, workers=args.workers)
        CACHE.write_text(json.dumps(cache, indent=1), encoding="utf-8")

    def groups_for(item: str) -> str:
        genes = sorted(doi_genes[item]["genes"], key=lambda g: GENE_ORDER[g.lower()])
        return ", ".join(g.lower() for g in genes)

    entries: list[str] = []
    entry_genes: list[set[str]] = []  # genes each entry belongs to (for per-gene export)
    used_keys: set[str] = set()
    report = []
    failures = []

    # sort by first gene, then identifier for stable output
    ordered = sorted(doi_genes, key=lambda d: (groups_for(d), d))

    for item in ordered:
        groups = groups_for(item)
        doi = doi_genes[item]["doi"]
        if doi in old_by_doi:
            e = old_by_doi[doi]
            key = e["key"]
            body = set_groups(e, groups)
            text = f"@Article{{{key},{body}}}\n"
            source = "existing bib"
        else:
            msg = cache.get(item, {})
            if not msg or "__error__" in msg:
                failures.append(item)
                report.append({"doi": doi or item, "genes": groups, "source": "FAILED", "key": ""})
                continue
            if item.startswith("pmid:"):
                key, text = pubmed_entry(item[5:], msg, groups)
                source = "pubmed"
            else:
                key, text = crossref_entry(item, msg, groups)
                source = "crossref"

        # suffix duplicate keys (a, b, c…) as JabRef does
        base = key
        n = 0
        while key in used_keys:
            n += 1
            key = base + chr(ord("a") + n - 1)
        if key != base:
            text = text.replace(f"@Article{{{base},", f"@Article{{{key},", 1)
        used_keys.add(key)
        entries.append(text)
        entry_genes.append(set(doi_genes[item]["genes"]))
        report.append({"doi": doi or item, "genes": groups, "source": source, "key": key})

    # Preserve old entries that are not linked to a current data row, so no
    # reference or citation key is silently lost.
    data_dois = {rec["doi"] for rec in doi_genes.values() if rec["doi"]}
    for e in old_entries:
        if e["doi"] and e["doi"] in data_dois:
            continue
        if e["key"] in used_keys:
            continue
        groups = ""
        m = re.search(r"groups\s*=\s*\{([^}]*)\}", e["fields"])
        if m:
            groups = m.group(1).strip()
        text = f"@Article{{{e['key']},{e['fields']}}}\n"
        used_keys.add(e["key"])
        entries.append(text)
        entry_genes.append(set())
        report.append({"doi": e["doi"], "genes": groups, "source": "existing only", "key": e["key"]})

    header = (
        "% nAChR mutation reference library — generated by data_curation/build_bib.py\n"
        f"% {len(entries)} papers, {len(doi_genes)} DOIs, {len(GENES)} gene groups.\n"
        "% Each paper appears once; `groups` lists every gene it has mutations for.\n"
        "% Import into JabRef (File > Import). Existing citation keys were preserved.\n\n"
    )
    out_path = OUT_DIR / "nachr_mutations_by_gene.bib"

    # JabRef group tree: one keyword group per gene. Entries are already tagged
    # with a `groups` field; these definitions make JabRef render the subgroups.
    grouping = ["@Comment{jabref-meta: grouping:",
                "0 AllEntriesGroup:;"]
    for g in GENES:
        grouping.append(f"1 KeywordGroup:{g.lower()}\\;0\\;groups\\;{g.lower()}\\;0\\;0\\;0\\;0\\;\\;\\;")
    grouping.append("}")
    group_block = "\n".join(grouping) + "\n"

    out_path.write_text(header + "\n".join(entries) + "\n" + group_block, encoding="utf-8")

    # Per-gene files — one self-contained .bib per subgroup (guaranteed to work
    # even if the group tree above is ignored). A paper with mutations in several
    # genes is present in each relevant file; JabRef dedupes by citation key.
    per_gene_dir = OUT_DIR / "per_gene"
    per_gene_dir.mkdir(parents=True, exist_ok=True)
    for g in GENES:
        body = [header.replace("gene groups.", f"gene groups.  [subgroup: {g.lower()}]")]
        body += [t for t, genes in zip(entries, entry_genes) if g in genes]
        (per_gene_dir / f"{g.lower()}.bib").write_text("\n".join(body), encoding="utf-8")
    (per_gene_dir / "README.txt").write_text(
        "One file per nAChR gene. Each file holds the FULL entries of the papers\n"
        "that report mutations in that gene, so it can be imported on its own.\n"
        "A paper with mutations in several genes appears in several files; when\n"
        "merged into one JabRef library the citation key dedupes them to one entry.\n",
        encoding="utf-8",
    )

    pd.DataFrame(report).to_csv(OUT_DIR / "bib_report.csv", index=False)

    print(f"\nWrote {out_path}")
    print(f"  entries: {len(entries)}")
    for label, src in [("linked, key reused", "existing bib"),
                       ("linked, Crossref", "crossref"),
                       ("linked, PubMed", "pubmed"),
                       ("unlinked, kept from old bib", "existing only")]:
        n = sum(1 for r in report if r["source"] == src)
        if n:
            print(f"  {label:28s} {n}")
    print(f"  failed lookups:    {len(failures)}")
    if failures:
        print("  failed DOIs:", ", ".join(failures[:10]), "…" if len(failures) > 10 else "")

    # group summary
    counts: dict[str, int] = {}
    for doi in doi_genes:
        for g in doi_genes[doi]["genes"]:
            counts[g] = counts.get(g, 0) + 1
    print("\nPapers per gene:")
    for g in GENES:
        if g in counts:
            print(f"  {g.lower():8s} {counts[g]:4d}")


if __name__ == "__main__":
    main()
