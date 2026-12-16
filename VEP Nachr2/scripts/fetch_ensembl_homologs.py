"""Fetch Ensembl Compara orthologues + paralogues (protein alignments to human) for the 16 CHRN genes.
Output: data/raw/conservation/{GENE}_{orthologues|paralogues}.json (raw REST payload). Resumable."""
import json, time, sys, urllib.request, urllib.error
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "conservation"; OUT.mkdir(parents=True, exist_ok=True)
GENES = ["CHRNA1","CHRNA2","CHRNA3","CHRNA4","CHRNA5","CHRNA6","CHRNA7","CHRNA9","CHRNA10","CHRNB1","CHRNB2","CHRNB3","CHRNB4","CHRND","CHRNE","CHRNG"]
for typ in ("orthologues", "paralogues"):
    for g in GENES:
        f = OUT / f"{g}_{typ}.json"
        if f.exists() and f.stat().st_size > 1000: continue
        url = f"https://rest.ensembl.org/homology/symbol/human/{g}?type={typ};sequence=protein;aligned=1;content-type=application/json"
        for attempt in range(5):
            try:
                with urllib.request.urlopen(url, timeout=120) as r: data = r.read()
                f.write_bytes(data); print(g, typ, len(data), flush=True); break
            except Exception as e:
                print("retry", g, typ, e, flush=True); time.sleep(5 * (attempt + 1))
        time.sleep(0.4)
