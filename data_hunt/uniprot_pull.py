"""Pull UniProt 'Mutagenesis' and 'Natural variant' features (with PubMed evidence ids) for the 16 nAChR genes x human/mouse/rat -> data_hunt/uniprot_features.csv
python -I data_hunt/uniprot_pull.py"""
import requests, re, json, time
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
genes = ["CHRNA1","CHRNA2","CHRNA3","CHRNA4","CHRNA5","CHRNA6","CHRNA7","CHRNA9","CHRNA10","CHRNB1","CHRNB2","CHRNB3","CHRNB4","CHRND","CHRNE","CHRNG"]
orgs = {"human": 9606, "mouse": 10090, "rat": 10116}
rows = []
for sp, tax in orgs.items():
    for g in genes:
        r = requests.get("https://rest.uniprot.org/uniprotkb/search", params={"query": f"(gene_exact:{g}) AND (organism_id:{tax}) AND (reviewed:true)", "format": "json", "fields": "accession,gene_names,sequence,ft_mutagen,ft_variant,ft_signal"}, timeout=90)
        for e in r.json().get("results", []):
            acc = e["primaryAccession"]; seq = e["sequence"]["value"]
            sig = [f for f in e.get("features", []) if f["type"] == "Signal"]
            for f in e.get("features", []):
                if f["type"] not in ("Mutagenesis", "Natural variant"): continue
                loc = f["location"]; s, en = loc["start"]["value"], loc["end"]["value"]
                alt = f.get("alternativeSequence", {})
                orig = alt.get("originalSequence", seq[s-1:en] if s == en else ""); new = alt.get("alternativeSequences", [])
                ev = sorted({x.get("id") for x in f.get("evidences", []) if x.get("source") == "PubMed"})
                rows.append({"species": sp, "gene": g, "acc": acc, "type": f["type"], "pos": s if s == en else f"{s}-{en}", "wt": orig, "mt": "|".join(new), "description": f.get("description", ""), "pmids": ";".join(ev), "ftid": f.get("featureId", "")})
        time.sleep(0.2)
    print(sp, len(rows), flush=True)
d = pd.DataFrame(rows); d.to_csv(HERE / "uniprot_features.csv", index=False); print(d.groupby(["species", "type"]).size())
