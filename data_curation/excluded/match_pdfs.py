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

fm = pd.read_excel('../../VEP Nachr2/data/raw/final_mapped.xlsx', sheet_name='unique_variants', dtype=object)
fm['pmid'] = fm['Reference(PMID)'].astype(str).str.replace(r'\.0$', '', regex=True)
fm['status_base'] = fm['mapping_status'].astype(str).str.split('+').str[0]
unres = fm[fm['AA position'].isna()].copy()

AA3 = {'Ala':'A','Arg':'R','Asn':'N','Asp':'D','Cys':'C','Glu':'E','Gln':'Q','Gly':'G',
       'His':'H','Ile':'I','Leu':'L','Lys':'K','Met':'M','Phe':'F','Pro':'P','Ser':'S',
       'Thr':'T','Trp':'W','Tyr':'Y','Val':'V'}

pdfs = sorted(Path('paywalled papers').glob('*.pdf'))
texts = {}
for p in pdfs:
    texts[p.name] = re.sub(r'\s+', ' ', pdf_text(p))

rows = []
for i, r in unres.iterrows():
    gene = str(r['nAChR subunit']).strip().upper()
    wt = str(r['Initial AA']).strip().upper()
    mt = str(r['New AA']).strip().upper()
    rep = str(r['original_position'])
    status = r['status_base']
    is_sub = len(mt) == 1 and mt in 'ACDEFGHIKLMNPQRSTVWY'
    try:
        rep_i = int(rep)
    except (ValueError, TypeError):
        rep_i = None
    hits = []
    for pn, t in texts.items():
        if not t:
            continue
        found = []
        for m in re.finditer(rf'\b{wt}(\d{{1,4}})([A-Z])\b', t):
            n, mm = m.group(1), m.group(2)
            if is_sub and mm != mt:
                continue
            if status == 'no_match' or rep_i is None or abs(int(n) - rep_i) <= 15:
                found.append(f'{wt}{n}{mm}')
        wt3 = [nm for nm, a in AA3.items() if a == wt]
        for w3 in wt3:
            for m in re.finditer(rf'\b{w3}(\d{{1,3}})\b', t):
                n = m.group(1)
                if status == 'no_match' or rep_i is None or abs(int(n) - rep_i) <= 15:
                    found.append(f'{w3}{n}')
        found = sorted(set(found))
        if found:
            hits.append((pn, found[:10]))
    rows.append({'pmid': r['pmid'], 'gene': gene, 'wt': wt, 'mt': mt,
                 'rep': rep, 'status': status, 'hits': hits})

matched = [r for r in rows if r['hits']]
unmatched = [r for r in rows if not r['hits']]
out = {
    'n_pdfs': len(pdfs),
    'n_matched': len(matched),
    'n_unmatched': len(unmatched),
    'matched': matched,
    'unmatched': unmatched,
}
json.dump(out, open('pdf_match_results.json', 'w'), indent=1, default=str)

print(f"PDFs: {len(pdfs)} | matched: {len(matched)} | unmatched: {len(unmatched)}")
print("\n=== MATCHED ===")
for r in matched:
    print(f"{r['gene']} {r['wt']}{r['rep']}{r['mt']} ({r['status']}) pmid={r['pmid'][:24]}")
    for pn, f in r['hits'][:2]:
        print(f"    <- {pn[:44]} :: {f}")
print("\n=== UNMATCHED ===")
for r in unmatched:
    print(f"{r['gene']} {r['wt']}{r['rep']}{r['mt']} ({r['status']}) pmid={r['pmid']}")
