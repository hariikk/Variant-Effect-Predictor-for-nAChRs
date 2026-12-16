import pandas as pd, re, sys, html
df=pd.read_pickle('results/discovery/wide/scored.pkl'); u=df[~df.seen].copy()
NA=re.compile(r"nicotinic|nAChR|acetylcholine receptor|CHRN[ABDEG]\d*|\bAChR",re.I)
OTH=re.compile(r"GABA|glycine receptor|GlyR|5-HT3|serotonin|P2X|muscarinic|sodium channel|NMDA|AMPA|integrin|chemokine",re.I)
u=u[(u.title.fillna('').apply(lambda t:bool(NA.search(t))))&(~u.title.fillna('').apply(lambda t:bool(OTH.search(t))))&(u.score>=int(sys.argv[3]) if len(sys.argv)>3 else 6)]
u=u.sort_values(['score','n_sub'],ascending=False).reset_index(drop=True)
a,b=int(sys.argv[1]),int(sys.argv[2])
MU=re.compile(r"mutat|mutant|variant|substitut|polymorph|missense|replac|alanine|cysteine",re.I)
for i,r in u.iloc[a:b].iterrows():
    ab=html.unescape(re.sub(r'<[^>]+>','',r.abstract or ''))
    sents=[s for s in re.split(r'(?<=[.])\s+',ab) if MU.search(s)]
    print(f"[{i}] {r.pmid} {r.year} s{r.score} n{r.n_sub} | {html.unescape(str(r.title))[:140]} | {str(r.journal)[:22]}\n    "+' '.join(sents)[:650])
