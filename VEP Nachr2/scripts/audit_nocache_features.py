"""Audit: rebuild the 82 features with the orchestrator cache DISABLED and compare to results/plus3_X.npz.  python scripts/audit_nocache_features.py"""
import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import vep_nachr2.data.loader as L
from vep_nachr2.data.reference import load_all_reference_sequences
from vep_nachr2.features.orchestrator import FeatureOrchestrator
from run_family_and_go import GatingExtractor, AllostericInteractionExtractor, load_all_pdb_resources
df, _ = L.dedupe_variants(L.load_mutation_data(data_file="plus3/final_mapped.xlsx")); df = df.reset_index(drop=True)
refs = load_all_reference_sequences("human"); pdb = load_all_pdb_resources()
base, names = FeatureOrchestrator(verbose=False).extract(df, ref_seqs=refs, use_cache=False)
X = np.hstack([base, GatingExtractor().extract(df, refs, pdb), AllostericInteractionExtractor().extract(df, refs, pdb)])
Xc = np.load(ROOT / "results" / "plus3_X.npz")["X"]
print("no-cache vs cached npz identical:", np.allclose(X, Xc, equal_nan=True), float(np.abs(X - Xc).max()))
