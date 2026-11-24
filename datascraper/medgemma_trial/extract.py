"""MedGemma/Gemma extraction trial — main entry point.

Two modes:
    python extract.py                     # extract candidate papers, resumable
    python extract.py --evaluate          # score a gold set and print F1

Extraction is species-agnostic (Human / Mouse / Rat / Other). The existing
pipeline hard-codes "mouse only"; here the model records the species and the
final loader decides what to keep.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

import config

sys.stdout.reconfigure(encoding="utf-8")

PROMPT = """\
You are an expert molecular biologist specialising in nicotinic acetylcholine
receptors (nAChRs). I will give you the full text of a scientific paper.
Extract EVERY missense/point mutation of a nAChR subunit whose functional effect
was measured with an ion-flow technique (electrophysiology, patch-clamp,
voltage-clamp, TEVC, whole-cell or single-channel recording, calcium/thallium
flux, FLIPR).

RULES:
1. Record the SPECIES of the subunit gene used (Human, Mouse, Rat, or Other),
   NOT the expression host. Mouse/rat/human cDNA expressed in Xenopus oocytes or
   HEK293 cells keeps its own species.
2. ONLY include rows where ion flow was actually measured. Skip binding assays,
   Western blots, microscopy-only studies.
3. effect classification:
   - "LOF": current/response decreased, channel failed to open, reduced efficacy/
     potency with functional impact, decreased Imax, faster desensitisation that
     abolishes function.
   - "GOF": current increased, enhanced opening, increased sensitivity/Imax,
     spontaneous openings, slower desensitisation, higher agonist potency.
   - "No net effect": no significant change. If you cannot determine the effect,
     SKIP the entry entirely.
4. modification_type is "Substitution" (single AA change), "Stop" (premature stop,
   New AA = "*"), "Deletion" (New AA = "del"), or "Frameshift" (New AA = "fs").
5. subunit must be one of: CHRNA1..7, CHRNA9, CHRNA10, CHRNB1..4, CHRND, CHRNE,
   CHRNG. Map alpha7->CHRNA7, beta2->CHRNB2, delta->CHRND, epsilon->CHRNE,
   gamma->CHRNG, etc.
6. aa_position: the residue number stated in the paper. initial_aa / new_aa are
   single-letter codes (uppercase). Use "*"/"del"/"fs" only per rule 4.
7. measuring_technique: the ion-flow method. pathology: associated disease, or "".
8. Extract ONLY mutations described in the text. Do NOT invent or echo examples.
   If there are no qualifying mutations, output exactly [].

Return ONLY a JSON array, no prose, no markdown fences.

PAPER TEXT:
"""


# ── backend ──────────────────────────────────────────────────────────────────
def call_backend(prompt: str) -> str:
    if config.BACKEND == "ollama":
        resp = requests.post(
            f"{config.OLLAMA_URL}/api/generate",
            json={
                "model": config.MODEL,
                "prompt": prompt,
                "stream": False,
                "format": config.OLLAMA_SCHEMA,
                "options": {"temperature": config.TEMPERATURE,
                            "num_ctx": config.OLLAMA_NUM_CTX,
                            "num_predict": config.OLLAMA_NUM_PREDICT},
            },
            timeout=config.OLLAMA_TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json().get("response", "")

    # vLLM (OpenAI-compatible)
    resp = requests.post(
        f"{config.VLLM_URL}/chat/completions",
        headers={"Authorization": f"Bearer {config.VLLM_API_KEY}"},
        json={
            "model": config.MODEL,
            "messages": [
                {"role": "system", "content": "You return only valid JSON."},
                {"role": "user", "content": prompt},
            ],
            "temperature": config.TEMPERATURE,
            "max_tokens": config.OLLAMA_NUM_PREDICT,
            "response_format": {"type": "json_object"},
        },
        timeout=config.OLLAMA_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def parse_response(raw: str) -> list[dict]:
    raw = raw.strip()
    if not raw:
        return []
    # strip markdown fences if the model ignores the schema
    raw = re.sub(r"^```(json)?|```$", "", raw, flags=re.M).strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\[.*\]", raw, re.S)
        if not m:
            return []
        data = json.loads(m.group(0))
    if isinstance(data, dict):  # vLLM json_object wraps in a key
        data = data.get("mutations", data.get("results", data))
    if not isinstance(data, list):
        return []
    return [d for d in data if isinstance(d, dict)]


# ── paper fetching (PMC JATS XML -> Unpaywall) ────────────────────────────────
def _get_pmcid(pmid: str) -> str:
    r = requests.get(
        "https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/",
        params={"ids": pmid, "format": "json", "tool": "medgemma_trial",
                "email": config.NCBI_EMAIL}, timeout=30)
    if r.ok:
        for rec in r.json().get("records", []):
            if rec.get("pmcid"):
                return rec["pmcid"]
    return ""


def _elem_text(el) -> str:
    return "".join(el.itertext()).strip() if el is not None else ""


def _parse_pmc_jats(xml_text: str) -> str:
    try:
        import xml.etree.ElementTree as ET
        root = ET.fromstring(xml_text)
    except Exception:
        return ""
    body = root.find(".//body")
    if body is None:
        return ""  # metadata/abstract only -> not real full text
    parts = []
    title = root.find(".//article-title")
    if title is not None:
        parts.append("TITLE: " + _elem_text(title))
    abstract = root.find(".//abstract")
    if abstract is not None:
        parts.append("ABSTRACT: " + _elem_text(abstract))
    parts.append("BODY: " + _elem_text(body))
    for tw in root.findall(".//table-wrap"):
        label = _elem_text(tw.find("label"))
        caption = _elem_text(tw.find("caption"))
        parts.append(f"TABLE {label}: {caption}\n{_elem_text(tw)}")
    text = "\n\n".join(parts)
    return text if len(text) > 500 else ""


def _fetch_pmc(pmcid: str) -> str:
    if not pmcid.startswith("PMC"):
        pmcid = "PMC" + pmcid
    r = requests.get(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
        params={"db": "pmc", "id": pmcid, "rettype": "xml", "retmode": "xml",
                "email": config.NCBI_EMAIL}, timeout=60)
    if not r.ok:
        return ""
    return _parse_pmc_jats(r.text)


def _extract_pdf(url: str) -> str:
    r = requests.get(url, timeout=60)
    if not r.ok:
        return ""
    try:
        import io
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(r.content))
        text = "\n".join((p.extract_text() or "") for p in reader.pages)
        return text if len(text) > 200 else ""
    except Exception:
        return ""


def _fetch_unpaywall(doi: str) -> str:
    r = requests.get(f"https://api.unpaywall.org/v2/{doi}",
                     params={"email": config.NCBI_EMAIL}, timeout=30)
    if not r.ok:
        return ""
    loc = r.json().get("best_oa_location") or {}
    pdf_url = loc.get("url_for_pdf")
    if pdf_url:
        text = _extract_pdf(pdf_url)
        if text:
            return text
    html_url = loc.get("url_for_landing_page") or loc.get("url")
    if html_url:
        r2 = requests.get(html_url, timeout=60)
        if r2.ok:
            text = _strip_html(r2.text)
            if text:
                return text
    return ""


def fetch_fulltext(pmid: str, doi: str = "") -> str:
    try:
        pmcid = _get_pmcid(pmid) if pmid else ""
        if pmcid:
            text = _fetch_pmc(pmcid)
            if text:
                return text
        if doi:
            text = _fetch_unpaywall(doi)
            if text:
                return text
    except Exception as e:
        # transient network/rate-limit errors -> treat as "no full text"
        print(f"  fetch error for {pmid}: {type(e).__name__}")
    return ""


def _strip_html(html: str) -> str:
    import html as _h
    txt = re.sub(r"<(script|style).*?</\1>", " ", html, flags=re.S | re.I)
    txt = re.sub(r"<[^>]+>", " ", txt)
    return _h.unescape(re.sub(r"\s+", " ", txt))


# ── validation ───────────────────────────────────────────────────────────────
AMINO = set("ACDEFGHIKLMNPQRSTVWY")


def validate(rows: list[dict], pmid: str) -> list[dict]:
    good = []
    for m in rows:
        if m.get("subunit") not in config.ALL_SUBUNITS:
            continue
        if m.get("modification_type") not in config.VALID_MOD_TYPES:
            continue
        if m.get("effect") not in config.VALID_EFFECTS:
            continue
        pos = m.get("aa_position")
        if not isinstance(pos, int) or pos < 1:
            continue
        ia, na = str(m.get("initial_aa", "")).upper(), str(m.get("new_aa", "")).upper()
        if m["modification_type"] == "Substitution":
            if len(ia) != 1 or ia not in AMINO or len(na) != 1 or na not in AMINO:
                continue
        m["Reference(PMID)"] = pmid
        m["species"] = m.get("species", "Other")
        good.append(m)
    return good


# ── extraction loop ──────────────────────────────────────────────────────────
def load_checkpoint() -> dict:
    if config.CHECKPOINT.exists():
        return json.loads(config.CHECKPOINT.read_text(encoding="utf-8"))
    return {"done": [], "rows": []}


def save_checkpoint(cp: dict):
    config.CHECKPOINT.write_text(json.dumps(cp, indent=2), encoding="utf-8")


def extract(candidates: pd.DataFrame, limit: int):
    cp = load_checkpoint()
    done = set(cp["done"])
    all_rows = cp["rows"]

    todo = candidates[~candidates["pmid"].astype(str).isin(done)]
    if limit:
        todo = todo.head(limit)

    print(f"{len(todo)} papers to extract (already done: {len(done)})")
    for i, row in enumerate(todo.itertuples(), start=1):
        pmid = str(row.pmid)
        doi = getattr(row, "doi", "")
        print(f"\n[{i}/{len(todo)}] PMID {pmid}")
        text = fetch_fulltext(pmid, doi)
        if not text:
            print("  no full text — skip")
            done.add(pmid)
            save_checkpoint(cp)
            continue
        text = text[: config.MAX_TEXT_CHARS]
        ok = False
        for attempt in range(config.MAX_RETRIES):
            try:
                raw = call_backend(PROMPT + text)
                rows = validate(parse_response(raw), pmid)
                all_rows.extend(rows)
                print(f"  extracted {len(rows)} valid rows")
                ok = True
                break
            except Exception as e:
                print(f"  attempt {attempt + 1} failed: {e}")
                time.sleep(3 * (attempt + 1))
        if not ok:
            print("  extraction failed after retries")
        done.add(pmid)
        cp["done"] = sorted(done)
        cp["rows"] = all_rows
        save_checkpoint(cp)

    cols = ["Reference(PMID)", "species", "subunit", "modification_type",
            "aa_position", "initial_aa", "new_aa", "effect",
            "measuring_technique", "pathology"]
    out = pd.DataFrame(all_rows)
    if len(out):
        out = out[[c for c in cols if c in out.columns]]
    out.to_excel(config.OUTPUT_XLSX, index=False)
    print(f"\nWrote {config.OUTPUT_XLSX} ({len(out)} rows)")


# ── gold-set evaluation ──────────────────────────────────────────────────────
def evaluate():
    if not config.GOLD_FILE.exists():
        sys.exit(f"No gold set at {config.GOLD_FILE}. Create an Excel with "
                 "columns: pmid, subunit, aa_position, initial_aa, new_aa, effect.")
    gold = pd.read_excel(config.GOLD_FILE, dtype=object)
    pred = pd.read_excel(config.OUTPUT_XLSX, dtype=object)

    def key(df):
        return (df["Reference(PMID)"].astype(str) + "|" + df["subunit"].astype(str)
                + "|" + df["aa_position"].astype(str) + "|"
                + df["initial_aa"].astype(str) + "|" + df["new_aa"].astype(str))

    gold["_k"] = key(gold); pred["_k"] = key(pred)
    tp = len(set(gold["_k"]) & set(pred["_k"]))
    fp = len(set(pred["_k"]) - set(gold["_k"]))
    fn = len(set(gold["_k"]) - set(pred["_k"]))
    p = tp / (tp + fp) if tp + fp else 0
    r = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * p * r / (p + r) if p + r else 0
    print(f"mutation-level: precision {p:.3f}  recall {r:.3f}  F1 {f1:.3f} "
          f"(tp={tp} fp={fp} fn={fn})")

    # effect agreement on matched mutations
    m = gold.merge(pred, on="_k", suffixes=("_g", "_p"))
    if len(m):
        acc = (m["effect_g"] == m["effect_p"]).mean()
        print(f"effect agreement on matched mutations: {acc:.3f} (n={len(m)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="max papers (0 = all)")
    ap.add_argument("--candidates", type=str, default=str(config.CANDIDATES))
    ap.add_argument("--model", type=str, default=None, help="override config.MODEL")
    ap.add_argument("--output", type=str, default=None, help="override config.OUTPUT_XLSX")
    args = ap.parse_args()

    if args.model:
        config.MODEL = args.model
    if args.output:
        config.OUTPUT_XLSX = Path(args.output)
    if args.evaluate:
        evaluate()
        return

    if not Path(args.candidates).exists():
        sys.exit(f"Candidates file not found: {args.candidates}")
    cand = pd.read_csv(args.candidates, dtype=object) if args.candidates.endswith(".csv") \
        else pd.read_excel(args.candidates, dtype=object)
    if "pmid" not in cand.columns:
        sys.exit("Candidates file needs a 'pmid' column")
    cand = cand[cand["pmid"].astype(str).str.isdigit()]
    # default: skip papers we already have data from
    if "do_not_fetch" in cand.columns:
        cand = cand[cand["do_not_fetch"].astype(str) != "True"]
    print(f"{len(cand)} candidate papers after filtering")
    extract(cand, args.limit)


if __name__ == "__main__":
    main()
