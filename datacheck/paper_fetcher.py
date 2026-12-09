"""
Full-text paper retrieval for datacheck.

Looks up a PMCID from PMID/DOI (NCBI idconv), then tries, in order:
  1. PubMed Central Open Access (XML full text)
  2. Unpaywall (PDF / HTML open-access mirror)

Returns (text, source) or (None, reason). Adapted from the datascraper's
`a try/paper_fetcher.py`; self-contained under datacheck/.
"""

import io
import time
import xml.etree.ElementTree as ET

import pdfplumber
import requests

import config


def lookup_pmcid(pmid: str) -> str:
    """PMID -> PMCID via the NCBI ID converter. Returns '' if none found."""
    if not pmid:
        return ""
    url = "https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/"
    params = {"ids": pmid, "format": "json", "tool": "vep-nachr-datacheck"}
    if config.NCBI_EMAIL:
        params["email"] = config.NCBI_EMAIL
    try:
        r = requests.get(url, params=params, timeout=60)
        r.raise_for_status()
        for rec in r.json().get("records", []):
            pmcid = rec.get("pmcid", "")
            if pmcid:
                return pmcid
    except Exception:
        pass
    return ""


class PaperFetcher:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "nAChR-VEP-DataCheck/1.0 (mailto:{})".format(config.NCBI_EMAIL)
        })

    def fetch(self, pmid: str, doi: str) -> tuple[str | None, str]:
        """Fetch full text for a paper, given its PMID and/or DOI."""
        pmcid = lookup_pmcid(pmid)
        if pmcid:
            text = self._fetch_from_pmc(pmcid)
            if text:
                return text, "pmc"
        if doi:
            text, source = self._fetch_from_unpaywall(doi)
            if text:
                return text, source
        if not pmcid and not doi:
            return None, "no PMCID or DOI"
        if not pmcid:
            return None, "no PMCID; no open-access Unpaywall copy"
        return None, "no open-access full text"

    def _request_with_retry(self, url, params=None, timeout=60, retries=3):
        for attempt in range(retries):
            try:
                return self.session.get(url, params=params, timeout=timeout)
            except requests.RequestException:
                time.sleep(2 ** attempt)
        return None

    # ---- PMC --------------------------------------------------------------
    def _fetch_from_pmc(self, pmcid: str) -> str | None:
        if not pmcid.startswith("PMC"):
            pmcid = f"PMC{pmcid}"
        url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        params = {"db": "pmc", "id": pmcid, "rettype": "xml", "retmode": "xml"}
        if config.NCBI_EMAIL:
            params["email"] = config.NCBI_EMAIL
        if config.NCBI_API_KEY:
            params["api_key"] = config.NCBI_API_KEY
        try:
            resp = self._request_with_retry(url, params=params)
            if resp is None or resp.status_code != 200:
                return None
            return self._parse_pmc_xml(resp.text)
        except Exception as e:
            print(f"    PMC fetch error for {pmcid}: {e}")
            return None

    def _parse_pmc_xml(self, xml_text: str) -> str | None:
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError:
            return None
        body_elem = root.find(".//body")
        if body_elem is None:
            return None
        body_text = self._get_element_text(body_elem)
        if len(body_text) < 500:
            return None
        parts = []
        title = root.find(".//article-title")
        if title is not None:
            parts.append("TITLE: " + self._get_element_text(title))
        abstract = root.find(".//abstract")
        if abstract is not None:
            parts.append("\nABSTRACT:\n" + self._get_element_text(abstract))
        parts.append("\nBODY:\n" + body_text)
        for table_wrap in root.findall(".//table-wrap"):
            label = table_wrap.find("label")
            caption = table_wrap.find("caption")
            label_text = self._get_element_text(label) if label is not None else ""
            caption_text = self._get_element_text(caption) if caption is not None else ""
            parts.append(f"\nTABLE {label_text}: {caption_text}\n"
                         + self._get_element_text(table_wrap))
        return "\n".join(parts)

    def _get_element_text(self, element) -> str:
        return "".join(element.itertext()).strip()

    # ---- Unpaywall ---------------------------------------------------------
    def _fetch_from_unpaywall(self, doi: str) -> tuple[str | None, str]:
        if not config.UNPAYWALL_EMAIL:
            return None, ""
        url = f"https://api.unpaywall.org/v2/{doi}"
        params = {"email": config.UNPAYWALL_EMAIL}
        try:
            resp = self._request_with_retry(url, params=params)
            if resp is None or resp.status_code != 200:
                return None, ""
            best_oa = resp.json().get("best_oa_location")
            if not best_oa:
                return None, ""
            pdf_url = best_oa.get("url_for_pdf")
            html_url = best_oa.get("url_for_landing_page")
            if pdf_url:
                text = self._download_and_extract_pdf(pdf_url)
                if text:
                    return text, "unpaywall_pdf"
            if html_url:
                text = self._download_html_text(html_url)
                if text:
                    return text, "unpaywall_html"
        except Exception as e:
            print(f"    Unpaywall error for {doi}: {e}")
        return None, ""

    def _download_and_extract_pdf(self, url: str) -> str | None:
        try:
            resp = self._request_with_retry(url, timeout=90)
            if resp is None or resp.status_code != 200:
                return None
            if "pdf" not in resp.headers.get("Content-Type", "") and resp.content[:5] != b"%PDF-":
                return None
            parts = []
            with pdfplumber.open(io.BytesIO(resp.content)) as pdf:
                for page in pdf.pages:
                    pt = page.extract_text()
                    if pt:
                        parts.append(pt)
                    for table in page.extract_tables() or []:
                        for row in table:
                            if row:
                                parts.append(" | ".join(str(c) if c else "" for c in row))
            full = "\n".join(parts)
            return full if len(full) > 100 else None
        except Exception as e:
            print(f"    PDF extraction error: {e}")
            return None

    def _download_html_text(self, url: str) -> str | None:
        try:
            resp = self._request_with_retry(url, timeout=90)
            if resp is None or resp.status_code != 200:
                return None
            from html.parser import HTMLParser

            class TextExtractor(HTMLParser):
                def __init__(self):
                    super().__init__()
                    self.parts = []
                    self.skip = 0

                def handle_starttag(self, tag, attrs):
                    if tag in ("script", "style"):
                        self.skip += 1

                def handle_endtag(self, tag):
                    if tag in ("script", "style") and self.skip:
                        self.skip -= 1

                def handle_data(self, data):
                    if not self.skip and data.strip():
                        self.parts.append(data.strip())

            p = TextExtractor()
            p.feed(resp.text)
            text = "\n".join(p.parts)
            return text if len(text) > 200 else None
        except Exception as e:
            print(f"    HTML extraction error: {e}")
            return None
