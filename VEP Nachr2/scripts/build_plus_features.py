"""Build the 82-column feature matrix and the 3-D distance matrix for a table version: results/<ver>_X.npz and results/d3_<ver>.npy (same recipe as audit_nocache_features.py).
python scripts/build_plus_features.py plus4"""
import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import vep_nachr2.data.loader as L
from vep_nachr2.config import RESULTS_DIR
from vep_nachr2.data.reference import load_all_reference_sequences
from vep_nachr2.features.orchestrator import FeatureOrchestrator
from vep_nachr2.features.spatial_encoding import structure_distance_matrix
from vep_nachr2.features.embeddings import EmbeddingExtractor
from run_family_and_go import GatingExtractor, AllostericInteractionExtractor, load_all_pdb_resources
ver = sys.argv[1]
df, _ = L.dedupe_variants(L.load_mutation_data(data_file=f"{ver}/final_mapped.xlsx")); df = df.reset_index(drop=True)
refs = load_all_reference_sequences("human"); pdb = load_all_pdb_resources()

class ReusedEmbeddingExtractor(EmbeddingExtractor):
    """ESM-2 masked-marginal scores are deterministic per (gene, position, wt, mt): reuse them from the previous table version and run the model only for variants it has never scored
    (the plain extractor re-runs the 150M model for every row and takes hours on CPU)."""
    prev = None
    def extract(self, df, ref_seqs=None, pdb_resources=None):
        out = np.full((len(df), 2), np.nan); key = list(zip(df.subunit, df.position.astype(int), df.wildtype_aa, df.variant_aa)); miss = []
        for i, k in enumerate(key):
            if k in self.prev: out[i] = self.prev[k]
            else: miss.append(i)
        print(f"ESM effect: reused {len(df) - len(miss)} rows, scoring {len(miss)} new variants", flush=True)
        if miss: out[miss] = super().extract(df.iloc[miss].reset_index(drop=True), ref_seqs, pdb_resources)
        return out
if len(sys.argv) > 2:                                   # python build_plus_features.py plus4 plus3  -> reuse ESM effect scores of plus3
    pdf, _ = L.dedupe_variants(L.load_mutation_data(data_file=f"{sys.argv[2]}/final_mapped.xlsx")); pdf = pdf.reset_index(drop=True)
    names0 = FeatureOrchestrator(verbose=False).get_feature_names(); i0 = names0.index("esm2_wt_logprob")
    Xp = np.load(RESULTS_DIR / f"{sys.argv[2]}_X.npz")["X"]; assert len(Xp) == len(pdf)
    ReusedEmbeddingExtractor.prev = {k: Xp[i, i0:i0 + 2] for i, k in enumerate(zip(pdf.subunit, pdf.position.astype(int), pdf.wildtype_aa, pdf.variant_aa))}
    ex = [ReusedEmbeddingExtractor() if isinstance(e, EmbeddingExtractor) else e for e in FeatureOrchestrator._get_default_extractors()]
    orch = FeatureOrchestrator(extractors=ex, verbose=False)
else:
    orch = FeatureOrchestrator(verbose=False)
base, names = orch.extract(df, ref_seqs=refs, use_cache=False)
X = np.hstack([base, GatingExtractor().extract(df, refs, pdb), AllostericInteractionExtractor().extract(df, refs, pdb)])
np.savez_compressed(RESULTS_DIR / f"{ver}_X.npz", X=X); print(ver, "X", X.shape)
D = structure_distance_matrix(df.subunit.values, df.position.values.astype(float)); np.save(RESULTS_DIR / f"d3_{ver}.npy", D); print("D3", D.shape)
df.to_csv(RESULTS_DIR / f"{ver}_rows.csv", index=False)
