"""Print a compact digest of unseen candidate abstracts that contain point-mutation tokens (sentences with the tokens), for hand review.  python -I -X utf8 data_hunt/abstract_digest.py START COUNT"""
import re, sys
import pandas as pd
c = pd.read_csv("data_hunt/candidates_pubmed.csv", dtype=str).fillna(""); c["n"] = c.n_variant_tokens.astype(int); c["score"] = c.score.astype(int)
NIC = re.compile(r"nicotinic|nAChR|AChR|acetylcholine receptor|CHRN[ABDEG]\d*|myasthen|nocturnal frontal", re.I)
EXCL = re.compile(r"conotoxin|toxin|insecticid|Drosophila|Anopheles|spinosad|neonicotinoid|mosquito|aphid|honey ?bee|nematode|C\. elegans|PDE6|CNGA|CNGB|snake|venom|GABA|glycine receptor|5-HT3|review|update|progress|overview|meta-analysis", re.I)
EFF = re.compile(r"increas|decreas|reduc|abolish|enhanc|potentiat|no effect|similar|unchanged|gain.of.function|loss.of.function|slow.channel|fast.channel|desensiti|hypersensitiv|non.?functional|attenuat|impair|prolong|accelerat|shift|EC50", re.I)
c = c[(c.n > 0) & (c.n <= 15) & c.apply(lambda r: bool(NIC.search(r.title + " " + r.abstract)) and not EXCL.search(r.title) and bool(EFF.search(r.abstract)), axis=1)].sort_values(["score"], ascending=False)
start, cnt = int(sys.argv[1]), int(sys.argv[2])
print(len(c), "abstracts total")
for r in c.iloc[start:start + cnt].itertuples():
    sents = re.split(r"(?<=[.;])\s+", r.abstract); keep = [s for s in sents if any(v in s for v in r.variants.split(";") if v)][:3]
    print(f"\n[{r.pmid}] {r.year} {r.pmcid or '-'} | {r.title[:95]} | {r.variants[:70]}\n   " + " // ".join(s[:260] for s in keep))
