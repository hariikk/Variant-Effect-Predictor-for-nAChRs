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

def conv(pmid):
    sub = fm[(fm['pmid'] == pmid) & (fm['status_base'].isin(['mature', 'precursor']))]
    m = (sub['status_base'] == 'mature').sum()
    p = (sub['status_base'] == 'precursor').sum()
    return 'mature' if (m > 0 and p == 0) else ('precursor' if (p > 0 and m == 0) else None)

ALIAS = {
    'CHRNA1': ['a1', 'alpha1', 'chrna1'], 'CHRNA2': ['a2', 'alpha2'],
    'CHRNA3': ['a3', 'alpha3'], 'CHRNA4': ['a4', 'alpha4'],
    'CHRNA5': ['a5', 'alpha5'], 'CHRNA6': ['a6', 'alpha6'],
    'CHRNA7': ['a7', 'alpha7'], 'CHRNA9': ['a9', 'alpha9'],
    'CHRNA10': ['a10', 'alpha10'], 'CHRNB1': ['b1', 'beta1'],
    'CHRNB2': ['b2', 'beta2'], 'CHRNB3': ['b3', 'beta3'],
    'CHRNB4': ['b4', 'beta4'], 'CHRND': ['delta', 'chrnd'],
    'CHRNE': ['epsilon', 'chrne'], 'CHRNG': ['gamma', 'chrng'],
}

pdfs = sorted(Path('paywalled papers').glob('*.pdf'))
texts = {p.name: re.sub(r'\s+', ' ', pdf_text(p)) for p in pdfs}

out = []
for i, r in unres.iterrows():
    if r['status_base'] == 'frame_ambiguous' and conv(r['pmid']):
        continue
    gene = str(r['nAChR subunit']).strip().upper()
    wt = str(r['Initial AA']).strip().upper()
    mt = str(r['New AA']).strip().upper()
    rep = str(r['original_position'])
    st = r['status_base']
    try:
        rep_i = int(rep)
    except ValueError:
        rep_i = None
    aliases = ALIAS.get(gene, [])
    contexts = []
    for pn, t in texts.items():
        if not t:
            continue
        for m in re.finditer(r'\b' + wt + r'(\d{1,4})([A-Z])\b', t):
            n, mm = m.group(1), m.group(2)
            if len(mt) == 1 and mm != mt:
                continue
            if st == 'no_match' or rep_i is None or abs(int(n) - rep_i) <= 20:
                s = max(0, m.start() - 200)
                e = min(len(t), m.end() + 200)
                ctx = t[s:e]
                has_gene = (gene.lower() in ctx.lower()) or any(a in ctx.lower() for a in aliases)
                contexts.append({'pos': n, 'mt': mm, 'gene_ok': has_gene, 'ctx': ctx[:300]})
    out.append({'gene': gene, 'mut': f'{wt}{rep}{mt}', 'status': st, 'pmid': r['pmid'][:24],
                'contexts': contexts[:8]})

for o in out:
    ok = [c for c in o['contexts'] if c['gene_ok']]
    print(f"\n{o['gene']} {o['mut']} ({o['status']}) pmid={o['pmid']}  total={len(o['contexts'])} gene_ok={len(ok)}")
    for c in ok[:3]:
        print(f"   [{c['pos']}{c['mt']}] {c['ctx'][:220]}")

json.dump(out, open('contexts.json', 'w'), indent=1, default=str)
print('\nsaved contexts.json | rows:', len(out))
