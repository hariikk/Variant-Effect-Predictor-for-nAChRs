# -*- coding: utf-8 -*-
"""Final Cys-loop homolog training-only rows: Absalom GABRB3 (v2 structure map, 4COF) + hand-curated ledger rows (GlyR/GABA-A, AlphaFold structure map).
Output data/raw/cysloop_aug_v3.csv. Each row carries map_quality (identical_wt / core / weak) and struct_dist.
python scripts/build_cysloop_aug_v3.py"""
import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import pandas as pd, requests
from Bio.Align import substitution_matrices
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from vep_nachr2.features.homolog_aug import structmap_to_a7
B62 = substitution_matrices.load("BLOSUM62")
v2 = pd.read_csv(ROOT / "data/raw/cysloop_aug_v2.csv")
L = pd.read_csv(ROOT / "data/raw/homolog_ledger.csv"); L = L[L.status == "included"]
rows = []
for r in L.itertuples():
    j = requests.get(f"https://rest.uniprot.org/uniprotkb/{r.uniprot}.json", timeout=60).json()
    seq = j["sequence"]["value"]; sig = [f for f in j["features"] if f["type"] == "Signal"]
    p = r.pos + (sig[0]["location"]["end"]["value"] if (sig and r.numbering == "mature") else 0)
    assert seq[p - 1] == r.wt, r
    m = structmap_to_a7(r.uniprot).set_index("h_pos")
    if p not in m.index: print("unmapped", r.homolog, r.wt, r.pos, r.mt); continue
    x = m.loc[p]
    if x.a7_wt == r.mt: continue
    q = "weak"
    if x.dist < 2.5 and B62[r.wt][x.a7_wt] >= 0: q = "core"
    if x.a7_wt == r.wt and x.dist < 2.5: q = "identical_wt"
    rows.append(dict(species="human", subunit="CHRNA7", position=int(x.a7_pos), wildtype_aa=x.a7_wt, variant_aa=r.mt, effect=r.effect, homolog=r.homolog,
                     src_pos=p, src_wt=r.wt, wt_identical=bool(x.a7_wt == r.wt), wt_blosum=int(B62[r.wt][x.a7_wt]), struct_dist=round(float(x.dist), 2),
                     pmid=str(r.pmid), doi=r.doi, technique=r.assay, map_quality=q, modification_type="Substitution", pathology=f"{r.homolog} disease",
                     entry_by="cysloop_aug_v3", n_papers=1, n_rows_merged=1, is_correct="Yes", original_position=int(x.a7_pos), mapping_status="cysloop_structalign"))
o = pd.concat([v2.assign(pmid=v2.pmid.astype(str)), pd.DataFrame(rows)], ignore_index=True)
o["entry_by"] = "cysloop_aug_v3"
dupk = o.duplicated(["position", "variant_aa"], keep=False)
if dupk.any(): print("duplicate (pos, mt) keys:\n", o[dupk][["homolog", "src_wt", "src_pos", "position", "wildtype_aa", "variant_aa", "effect", "map_quality"]])
conf = o.groupby(["position", "variant_aa"]).effect.nunique(); conf = conf[conf > 1].index
o = o[~o.set_index(["position", "variant_aa"]).index.isin(conf)]
o = o.drop_duplicates(["position", "variant_aa"], keep="first").reset_index(drop=True)
print(len(o), "rows"); print(pd.crosstab([o.homolog, o.map_quality], o.effect))
o.to_csv(ROOT / "data/raw/cysloop_aug_v3.csv", index=False)
