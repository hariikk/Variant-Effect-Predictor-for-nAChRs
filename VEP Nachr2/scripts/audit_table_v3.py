"""Independent audit of the v3 table (data/raw/plus3/final_mapped.xlsx) as used by the loader. python scripts/audit_table_v3.py"""
import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import vep_nachr2.data.loader as L
from vep_nachr2.data.reference import load_all_reference_sequences
raw = pd.read_excel(ROOT / "data/raw/plus3/final_mapped.xlsx", sheet_name="unique_variants")
df, conf = L.dedupe_variants(L.load_mutation_data(data_file="plus3/final_mapped.xlsx")); df = df.reset_index(drop=True)
ref = load_all_reference_sequences("human")
print("raw sheet rows", len(raw), "-> loader+dedupe rows", len(df), "| within-species conflict rows dropped", len(conf))
print("labels:", df.effect.value_counts().to_dict(), "| species:", df.species.value_counts().to_dict())
h = df[df.species == "human"]
bad = [(r.subunit, r.position, r.wildtype_aa, ref[r.subunit][r.position - 1]) for r in h.itertuples() if ref[r.subunit][r.position - 1] != r.wildtype_aa]
print("human rows whose WT != human reference at the recorded position:", len(bad), bad[:5])
nh = df[df.species != "human"]; mism = sum(ref[r.subunit][r.position - 1] != r.wildtype_aa for r in nh.itertuples())
print("non-human rows whose WT != human residue at mapped position (expected: species differences):", mism, "of", len(nh))
print("variant == WT rows:", int((df.wildtype_aa == df.variant_aa).sum()), "| position outside reference:", int(sum(not (1 <= r.position <= len(ref[r.subunit])) for r in df.itertuples())))
k = df.duplicated(["species", "subunit", "position", "wildtype_aa", "variant_aa"], keep=False); print("duplicate (species,gene,pos,wt,mt) keys after dedupe:", int(k.sum()))
x = df.duplicated(["subunit", "position", "wildtype_aa", "variant_aa"], keep=False); print("rows sharing a (gene,pos,wt,mt) key with a row of another species:", int(x.sum()))
print("rows with no PMID:", int(df.pmid.isna().sum()), "| rows per entry_by:", df.entry_by.astype(str).value_counts().head(6).to_dict())
print("label-less / unexpected labels:", set(df.effect) - {"LOF", "No net effect", "GOF"})
