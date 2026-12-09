import sys, re, json, logging
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')
logging.getLogger('pypdf').setLevel(logging.ERROR)
logging.getLogger('pdfminer').setLevel(logging.ERROR)
import pandas as pd
from pypdf import PdfReader

def pdf_text(p):
    try:
        r = PdfReader(str(p))
        return ' '.join((pg.extract_text() or '') for pg in r.pages)
    except Exception:
        try:
            from pdfminer.high_level import extract_text
            return extract_text(str(p))
        except Exception:
            return ''

def despace(t):
    """Collapse whitespace and join letter-spaced tokens; keep word spaces."""
    t = re.sub(r'(?<=\b\w) (?=\w\b)', '', t)
    return re.sub(r'\s+', ' ', t).strip()

def strip_all(t):
    return re.sub(r'\s+', '', t)

AA3 = {'Ala':'A','Arg':'R','Asn':'N','Asp':'D','Cys':'C','Glu':'E','Gln':'Q','Gly':'G',
       'His':'H','Ile':'I','Leu':'L','Lys':'K','Met':'M','Phe':'F','Pro':'P','Ser':'S',
       'Thr':'T','Trp':'W','Tyr':'Y','Val':'V'}
AA1_TO_3 = {v: k for k, v in AA3.items()}

here = Path(__file__).resolve().parent
fm = pd.read_excel(here / '../../VEP Nachr2/data/raw/final_mapped.xlsx',
                   sheet_name='unique_variants', dtype=object)
fm['pmid'] = fm['Reference(PMID)'].astype(str).str.replace(r'\.0$', '', regex=True)
fm['status_base'] = fm['mapping_status'].astype(str).str.split('+').str[0]
unres = fm[fm['AA position'].isna()].copy()

pdfs = sorted(Path('paywalled papers').glob('*.pdf')) + sorted(Path('paywalled papers2').glob('*.pdf'))
texts = {}
for p in pdfs:
    raw = pdf_text(p)
    texts[p.name] = {'raw': re.sub(r'\s+', ' ', raw).strip(), 'flat': strip_all(raw)}

print(f"PDFs loaded: {len(texts)} | unresolved rows: {len(unres)}\n")

def find_hits(row):
    gene = str(row['nAChR subunit']).strip().upper()
    wt = str(row['Initial AA']).strip().upper()
    mt = str(row['New AA']).strip().upper()
    rep = str(row['original_position'])
    status = row['status_base']
    wt3 = AA1_TO_3.get(wt, '')
    mt3 = AA1_TO_3.get(mt, '')
    is_sub = len(mt) == 1 and mt in AA3.values()
    out = []
    for pn, t in texts.items():
        flat = t['flat']
        if not flat:
            continue
        hits = []
        # 1-letter: Wt<pos>Mt  e.g. S247F ; also Wt<pos> alone
        for pat in [rf'{wt}{rep}{mt}', rf'{wt}{rep}']:
            for m in re.finditer(pat, flat):
                hits.append((m.start(), m.group(0), '1L'))
        # 3-letter: Ser247Phe / Ser247 / Ser247
        if wt3:
            for pat in [rf'{wt3}{rep}{mt3}', rf'{wt3}{rep}']:
                for m in re.finditer(pat, flat):
                    hits.append((m.start(), m.group(0), '3L'))
        # For no_match/off-frame rows, also loose: any {Wt}{Mt} near the gene
        if not hits and status in ('no_match', 'ambiguous', 'no_reference'):
            for m in re.finditer(rf'{wt}([0-9]{{1,4}}){mt}', flat):
                hits.append((m.start(), m.group(0), 'any'))
        hits = sorted(set(hits))
        if hits:
            disp = despace(t['raw'])
            # re-locate in display text is unreliable; just report the flat hit + a raw window
            contexts = []
            for pos, tok, kind in hits[:8]:
                s = max(0, pos - 120)
                e = min(len(flat), pos + 120)
                contexts.append(f'[{tok}] …{despace(flat[s:e])}…')
            out.append((pn, contexts))
    return out

for _, r in unres.iterrows():
    gene = str(r['nAChR subunit']).strip().upper()
    wt = str(r['Initial AA']).strip().upper()
    mt = str(r['New AA']).strip().upper()
    rep = str(r['original_position'])
    st = r['status_base']
    hits = find_hits(r)
    print(f"{gene} {wt}{rep}{mt} [{st}] pmid={r['pmid']}")
    if hits:
        for pn, ctx in hits[:3]:
            print(f"   <- {pn[:60]}")
            for c in ctx[:3]:
                print(f"        {c[:220]}")
    else:
        print("    (no hits)")
