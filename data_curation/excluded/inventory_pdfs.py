import sys, re, logging
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')
logging.getLogger('pypdf').setLevel(logging.ERROR)
logging.getLogger('pdfminer').setLevel(logging.ERROR)
from pypdf import PdfReader

def pdf_text(p):
    try:
        r = PdfReader(str(p))
        pages = r.pages[:3]
        return ' '.join((pg.extract_text() or '') for pg in pages)
    except Exception:
        try:
            from pdfminer.high_level import extract_text
            return extract_text(str(p), maxpages=3)
        except Exception:
            return ''

# Normalise letter-spaced extraction ("M u t a t i o n" -> "Mutation") for searching,
# but keep the raw text for the title print.
def despace(t):
    t = re.sub(r'(?<=\b\w) (?=\w\b)', '', t)   # remove space between two single-letter tokens
    return re.sub(r'\s+', ' ', t)

DOI_RE = re.compile(r'10\.\d{4,9}/[-._;()/:A-Za-z0-9]+')

here = Path(__file__).resolve().parent
for folder in ['paywalled papers', 'paywalled papers2']:
    d = here / folder
    pdfs = sorted(d.glob('*.pdf'))
    print(f"\n========== {folder} ({len(pdfs)} PDFs) ==========")
    for p in pdfs:
        try:
            raw = pdf_text(p)
        except Exception as e:
            print(f"\n--- {p.name}\n    ERROR {e}")
            continue
        t = re.sub(r'\s+', ' ', raw).strip()
        dsp = despace(raw)
        doi = DOI_RE.search(dsp)
        # find PMID-like 7-8 digit number
        pmid = re.search(r'\b(?:PMID|PubMed)[:\s#]*(\d{7,8})\b', dsp)
        print(f"\n--- {p.name}")
        print(f"    DOI: {doi.group(0) if doi else 'none'}   PMID: {pmid.group(1) if pmid else 'none'}")
        print(f"    title: {dsp[:320]}")
