import sys, json, os, shutil
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')

here = Path(__file__).resolve().parent
dst = Path(os.environ.get('TEMP', '/tmp')) / 'nachr_pdfs'
dst.mkdir(parents=True, exist_ok=True)

mp = {}
i = 0
for folder in ['paywalled papers', 'paywalled papers2']:
    for p in sorted((here / folder).glob('*.pdf')):
        short = f'{i:03d}.pdf'
        try:
            # Try direct copy first (works for short paths)
            shutil.copy2(p, dst / short)
        except OSError:
            # Windows long-path fallback via extended-length prefix
            src = p.resolve()
            src_long = '\\\\?\\' + str(src).replace('/', '\\')
            with open(src_long, 'rb') as f, open(dst / short, 'wb') as g:
                g.write(f.read())
        mp[short] = p.name
        i += 1

json.dump(mp, open(dst / '_names.json', 'w', encoding='utf-8'), indent=1)
print(f'copied {i} PDFs to {dst}')
for short in sorted(mp, key=lambda s: int(s[:3])):
    print(f'{short} <- {mp[short][:80]}')
