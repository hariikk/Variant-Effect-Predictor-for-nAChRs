"""Position maps between the 16 human CHRN genes (Ensembl Compara paralogue alignments).

pos_map[(g, h)] is an int array indexed by 1-based position in gene g's reference sequence; value = the aligned
1-based position in gene h's reference sequence, or 0 when gap / unmapped.
Used for in-fold cross-gene label transfer (see vep_nachr2/features/label_transfer.py).
"""
from __future__ import annotations
import json
import numpy as np
from vep_nachr2.features.deep_conservation import RAW, _map_ref_to_ens
from vep_nachr2.data.reference import load_reference_sequence

GENES = ["CHRNA1","CHRNA2","CHRNA3","CHRNA4","CHRNA5","CHRNA6","CHRNA7","CHRNA9","CHRNA10",
         "CHRNB1","CHRNB2","CHRNB3","CHRNB4","CHRND","CHRNE","CHRNG"]


def build_pos_maps() -> dict:
    refs = {g: load_reference_sequence(g).upper() for g in GENES}
    ens_id, ens_seq, ref2ens = {}, {}, {}
    for g in GENES:
        d = json.loads((RAW / f"{g}_paralogues.json").read_text())["data"][0]
        ens_id[g] = d["id"]
        h0 = json.loads((RAW / f"{g}_orthologues.json").read_text())["data"][0]["homologies"][0]
        ens_seq[g] = "".join(c for c in h0["source"]["align_seq"] if c != "-").upper().replace("*", "")
        ref2ens[g] = _map_ref_to_ens(refs[g], ens_seq[g])
    id2g = {v: k for k, v in ens_id.items()}
    out = {}
    for g in GENES:
        hs = json.loads((RAW / f"{g}_paralogues.json").read_text())["data"][0]["homologies"]
        # source ens index -> ref pos of g
        ens2ref_g = np.zeros(len(ens_seq[g]) + 1, dtype=int)
        for rp in range(1, len(refs[g]) + 1):
            e = ref2ens[g][rp]
            if e >= 0:
                ens2ref_g[e] = rp
        for hh in hs:
            tid = hh["target"]["id"]
            if tid not in id2g:
                continue
            h = id2g[tid]
            s, t = hh["source"]["align_seq"], hh["target"]["align_seq"]
            m = np.zeros(len(refs[g]) + 1, dtype=int)
            si = ti = 0
            # target ungapped index -> ref pos of h
            ens2ref_h = np.zeros(len(ens_seq[h]) + 1, dtype=int)
            for rp in range(1, len(refs[h]) + 1):
                e = ref2ens[h][rp]
                if e >= 0:
                    ens2ref_h[e] = rp
            for a, b in zip(s, t):
                if a != "-" and b != "-":
                    if si < len(ens2ref_g) and ti < len(ens2ref_h):
                        rg, rh = ens2ref_g[si], ens2ref_h[ti]
                        if rg > 0:
                            m[rg] = rh
                if a != "-": si += 1
                if b != "-": ti += 1
            out[(g, h)] = m
    return out
