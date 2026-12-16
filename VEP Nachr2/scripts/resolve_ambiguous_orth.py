"""Test each numbering-ambiguous row against ortholog frames (human/mouse/rat/chicken/torpedo, precursor+mature);
map any matching ortholog position back to human by global alignment; report supported human positions."""
import sys, json, re, pathlib, requests, pandas as pd
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
from Bio import SeqIO, Align
from vep_nachr2.data.reference import load_reference_sequence
R = pathlib.Path("data/raw/reference_sequences")
al = Align.PairwiseAligner(); al.mode = "global"; al.substitution_matrix = Align.substitution_matrices.load("BLOSUM62"); al.open_gap_score = -10; al.extend_gap_score = -0.5
def readfa(p):
    return {r.id: str(r.seq) for r in SeqIO.parse(p, "fasta")}
sig_cache = pathlib.Path("data/raw/reference_sequences/other/signal.json")
sig = json.loads(sig_cache.read_text()) if sig_cache.exists() else {}
def signal_len(acc):
    if acc in sig: return sig[acc]
    j = requests.get(f"https://rest.uniprot.org/uniprotkb/{acc}.json", timeout=60).json()
    n = 0
    for f in j.get("features", []):
        if f["type"] == "Signal": n = f["location"]["end"]["value"]
    sig[acc] = n; sig_cache.write_text(json.dumps(sig)); return n
# gene -> list of (label, seq, signal_len)
GENE_ACC = {}
for fa in (R / "other").glob("*.fasta"):
    for rid, s in readfa(fa).items():
        m = re.search(r"GN=(\S+)", "")  # headers lost in id; reparse below
for fa in (R / "other").glob("*.fasta"):
    for rec in SeqIO.parse(fa, "fasta"):
        gn = re.search(r"GN=(\S+)", rec.description); org = re.search(r"OS=(.+?) OX", rec.description)
        if not gn: continue
        g = gn.group(1).upper()
        if not g.startswith("CHRN"): g = g
        acc = rec.id.split("|")[1]
        GENE_ACC.setdefault(g, []).append((f"{org.group(1)[:8]}:{acc}", str(rec.seq), acc))
# unnamed Torpedo/xenopus/chick alpha -> CHRNA1 already
def orthologs(g):
    out = [("human", load_reference_sequence(g), None)]
    for sp in ("mouse", "rat"):
        p = R / sp / f"{g}.fasta"
        if p.exists(): out.append((sp, str(next(SeqIO.parse(p, "fasta")).seq), None))
    for lab, s, acc in GENE_ACC.get(g, []): out.append((lab, s, acc))
    return out
from normalize_positions import SIGNAL_PEPTIDE_LENGTHS as SPL
def tohuman(hseq, oseq, q):
    a = al.align(hseq, oseq)[0]
    # aligned coordinate arrays
    for (hs, he), (os_, oe) in zip(*a.aligned):
        if os_ <= q - 1 < oe: return hs + (q - 1 - os_) + 1
    return None
v = pd.read_excel("../data_curation/excluded/numbering_resolutions_review.xlsx", sheet_name="unresolved_flag")
v = v[v.note.astype(str).str.contains("needs paper")]
rows = []
for _, r in v.iterrows():
    g, pos, wt, mt = r.gene, int(r.reported_position), r.wt, r.mt
    H = load_reference_sequence(g); support = {}
    for lab, s, acc in orthologs(g):
        slen = (SPL.get(lab, {}).get(g) if lab in SPL else None)
        if lab in ("human", "mouse", "rat"): slen = SPL[lab][g]
        else: slen = signal_len(acc)
        for frame, off in (("prec", 0), ("mat", slen)):
            q = pos + off
            if 1 <= q <= len(s) and s[q-1] == wt:
                hp = tohuman(H, s, q)
                if hp and H[hp-1] == wt:
                    support.setdefault(int(hp), []).append(f"{lab.split(':')[0]}-{frame}")
    rows.append(dict(gene=g, rep=f"{wt}{pos}{mt}", eff=r.Effect, pmid=r.PMID, support={k: v_ for k, v_ in sorted(support.items())}))
json.dump(rows, open("results/numbering/ambig_orth.json", "w"), indent=1)
for o in rows:
    print(f"{o['gene']} {o['rep']} {o['eff']} [{o['pmid']}]")
    for hp, labs in o["support"].items(): print(f"    human {hp}: {', '.join(labs)}")
