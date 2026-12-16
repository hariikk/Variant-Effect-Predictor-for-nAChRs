"""Score new missense variants with the final model (ExtraTrees, min_samples_leaf=2, 82 features + 7 sequence-window and 7 non-local 3-D neighbour-encoding columns), trained on the whole v3 table.

Input CSV columns: gene (e.g. CHRNA7), position (human PRECURSOR numbering as used in data/raw/plus3/final_mapped.xlsx), wt, mt  [, species (default human)]
Output CSV: the input plus p_LOF, p_NNE, p_GOF, predicted class, and flags.

Caveats (read before using the numbers):
  * The neighbour encoding uses the labelled variants of the same subunit in the training table; a variant far from any labelled variant gets a weak encoding, and for a subunit absent from the table the model has no gene-specific information (leave-one-gene-out macro-F1 ~0.51).
  * Standard 5-fold CV macro-F1 of this model on the table is ~0.70 per seed (Run 66); that is not the expected accuracy for variants from a new study or a new subunit.
  * Run 66: for a variant with no labelled variant within 5 residues or 10 A in its subunit the two neighbour blocks carry no information; the flag no_labelled_neighbours marks these (leave-one-subunit-out macro-F1 is ~0.50).
  * The ESM-2 PCA columns are fitted without labels on the training table plus the queries (as in every CV run), so rerunning with other queries changes them slightly.
  * A query that is already a row of the table gets flag in_training_table=True; its prediction is then NOT out-of-sample.
  * --provenance (Run 67): adds five columns that describe how a variant was studied (assay class tevc/patch/other/both, disease-annotated yes/no); the query CSV then needs the columns
    assay and disease_annotated (0/1). CV macro-F1 rises 0.697 -> 0.715 on the table, but this reflects literature reporting habits (disease-linked variants are rarely 'no net effect'); see vep_nachr2/features/provenance.py.
    python scripts/predict_variants.py queries.csv out.csv [--n-seeds 20] [--provenance]"""
import sys, argparse, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import vep_nachr2.data.loader as L
from vep_nachr2.data.reference import load_all_reference_sequences
from vep_nachr2.features.neighbour_encoding import neighbour_encoding
from vep_nachr2.features.spatial_encoding import spatial_encoding, structure_distance_matrix
from sklearn.ensemble import ExtraTreesClassifier
from run_family_and_go import full_features
CLASSES = ["LOF", "No net effect", "GOF"]
ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("--n-seeds", type=int, default=20); ap.add_argument("--table", default="plus3"); ap.add_argument("--provenance", action="store_true"); a = ap.parse_args()
train, _ = L.dedupe_variants(L.load_mutation_data(data_file=f"{a.table}/final_mapped.xlsx")); train = train.reset_index(drop=True)
y = train.effect.map({c: i for i, c in enumerate(CLASSES)}).values
q = pd.read_csv(a.inp); q.columns = [c.strip().lower() for c in q.columns]
for c in ("gene", "position", "wt", "mt"): assert c in q.columns, f"missing column {c}"
q["species"] = q["species"].str.lower() if "species" in q.columns else "human"
ref = load_all_reference_sequences("human"); flags = []
for r in q.itertuples():
    f = []
    if r.gene not in ref: f.append("unknown_gene")
    elif not (1 <= int(r.position) <= len(ref[r.gene])): f.append("position_out_of_range")
    elif r.species == "human" and ref[r.gene][int(r.position) - 1] != r.wt: f.append(f"wt_mismatch(ref={ref[r.gene][int(r.position) - 1]})")
    flags.append(f)
ok = np.array([not any(x.startswith(("unknown", "position_out")) for x in f) for f in flags])
qq = q[ok].reset_index(drop=True)
qdf = pd.DataFrame({"species": qq.species, "subunit": qq.gene, "position": qq.position.astype(int), "wildtype_aa": qq.wt, "variant_aa": qq.mt, "effect": "LOF", "modification_type": "Substitution"})
for c in train.columns:
    if c not in qdf.columns: qdf[c] = np.nan
qdf = qdf[train.columns]
# the 16 ESM-2 PCA features are an unsupervised PCA fitted on whatever rows are passed in (same as in all CV runs), so train and query rows are featurised TOGETHER
Xall = full_features(pd.concat([train, qdf], ignore_index=True)); X, Xq = Xall[:len(train)], Xall[len(train):]
if a.provenance:
    from vep_nachr2.features.provenance import provenance_columns
    assert "assay" in q.columns and "disease_annotated" in q.columns, "--provenance needs query columns assay (tevc/patch/other/both) and disease_annotated (0/1)"
    amap = {"tevc": "TEVC", "patch": "Patch-clamp", "both": "TEVC; Patch-clamp", "other": "binding"}
    assert q["assay"].str.lower().isin(amap).all(), "assay must be one of tevc, patch, other, both"
    qa = q[ok].reset_index(drop=True)
    X = np.hstack([X, provenance_columns(train.technique, train.pathology)])
    Xq = np.hstack([Xq, provenance_columns(qa["assay"].str.lower().map(amap), np.where(qa["disease_annotated"].astype(int) == 1, "yes", None))])
gene_all = np.r_[train.subunit.values, qdf.subunit.values]; pos_all = np.r_[train.position.values, qdf.position.values].astype(float); y_all = np.r_[y, np.zeros(len(qdf), int)]
tr = np.arange(len(train)); qi = np.arange(len(train), len(train) + len(qdf))
D3 = structure_distance_matrix(gene_all, pos_all)  # within-subunit 3-D distances (Run 66 non-local block); labels never enter this matrix
Etr = np.hstack([neighbour_encoding(tr, tr, gene_all, pos_all, y_all, loo=True), spatial_encoding(tr, tr, D3, pos_all, y_all, loo=True)])
Eq = np.hstack([neighbour_encoding(qi, tr, gene_all, pos_all, y_all, loo=False), spatial_encoding(qi, tr, D3, pos_all, y_all, loo=False)])
for j, i in enumerate(np.where(ok)[0]):  # neighbour counts are columns 3 (sequence block) and 10 (3-D block)
    if Eq[j, 3] == 0 and Eq[j, 10] == 0: flags[i].append("no_labelled_neighbours(prediction rests on the base features)")
P = np.zeros((len(qdf), 3))
for s in range(a.n_seeds):
    P += ExtraTreesClassifier(500, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=-1, random_state=s).fit(np.hstack([X, Etr]), y).predict_proba(np.hstack([Xq, Eq]))
P /= a.n_seeds
key = set(zip(train.species, train.subunit, train.position, train.wildtype_aa, train.variant_aa))
out = qq.copy(); out["p_LOF"], out["p_NNE"], out["p_GOF"] = P[:, 0], P[:, 1], P[:, 2]; out["predicted"] = [CLASSES[i] for i in P.argmax(1)]
out["in_training_table"] = [(r.species, r.subunit, r.position, r.wildtype_aa, r.variant_aa) in key for r in qdf.itertuples()]
out["flags"] = [";".join(f) for f, k in zip(flags, ok) if k]
bad = q[~ok].copy(); bad["flags"] = [";".join(f) for f, k in zip(flags, ok) if not k]
pd.concat([out, bad], ignore_index=True).to_csv(a.out, index=False); print(f"wrote {len(out)} predictions ({len(bad)} rejected) to {a.out}")
