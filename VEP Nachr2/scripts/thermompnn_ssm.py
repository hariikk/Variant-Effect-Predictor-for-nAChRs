"""Run ThermoMPNN site-saturation mutagenesis on the project's PDB chains (GPU).
Output: data/processed/thermompnn_ssm.csv with columns gene, ref_pos, wt, mt, ddG_pred.
ThermoMPNN repo expected at <repo root>/ThermoMPNN-upstream (git-ignored clone of Kuhlman-Lab/ThermoMPNN).
Positive ddG_pred = destabilising (ThermoMPNN convention). Single-chain context (neighbouring subunits ignored)."""
import sys, types, importlib.machinery, os, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
m = types.ModuleType("wandb"); m.__spec__ = importlib.machinery.ModuleSpec("wandb", None); m.__version__ = "0"
sys.modules["wandb"] = m
ROOT = Path(__file__).resolve().parents[1]
TM = ROOT.parent / "ThermoMPNN-upstream"
sys.path[:0] = [str(TM), str(TM / "analysis"), str(ROOT)]
import numpy as np, pandas as pd, torch
from omegaconf import OmegaConf
from Bio import Align
from datasets import Mutation
from protein_mpnn_utils import alt_parse_PDB
from thermompnn_benchmarking import get_trained_model
from SSM import get_ssm_mutations
from vep_nachr2.config import PDB_MAPPING, STRUCTURE_DIR
from vep_nachr2.data.reference import load_reference_sequence

cfg = OmegaConf.load(TM / "local.yaml")
cfg = OmegaConf.merge(cfg, OmegaConf.create({
    "training": {"num_workers": 8, "learn_rate": 0.001, "epochs": 100, "lr_schedule": True},
    "model": {"hidden_dims": [64, 32], "subtract_mut": True, "num_final_layers": 2, "freeze_weights": True,
              "load_pretrained": True, "lightattn": True, "lr_schedule": True}}))
cfg.platform.thermompnn_dir = str(TM)
model = get_trained_model(model_name=str(TM / "models" / "thermoMPNN_default.pt"), config=cfg, override_custom=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); model = model.eval().to(dev)

al = Align.PairwiseAligner(); al.mode = "global"
al.substitution_matrix = Align.substitution_matrices.load("BLOSUM62"); al.open_gap_score = -10; al.extend_gap_score = -0.5
rows = []
cache = {}
for gene, info in PDB_MAPPING.items():
    pdb = STRUCTURE_DIR / info["pdb_id"] / f"{info['pdb_id']}.pdb"
    key = (info["pdb_id"], info["chain"])
    if key not in cache:
        mp = alt_parse_PDB(str(pdb), info["chain"])
        muts = []
        for mstr in get_ssm_mutations(mp[0]):
            if mstr is None:
                muts.append(None); continue
            muts.append(Mutation(position=int(mstr[1:-1]), wildtype=mstr[0], mutation=mstr[-1], ddG=None, pdb=mp[0]["name"]))
        with torch.no_grad():
            pred, _ = model(mp, muts)
        seq = mp[0]["seq"]
        cache[key] = (seq, [(mu, o["ddG"].cpu().item()) for mu, o in zip(muts, pred) if mu is not None])
    seq, preds = cache[key]
    ref = load_reference_sequence(gene).upper()
    s2 = seq.replace("-", "")
    aln = al.align(ref, seq.replace("-", "X"))[0]
    # seq index -> ref pos
    idx2ref = {}
    for (r0, r1), (q0, q1) in zip(*aln.aligned):
        for k in range(r1 - r0):
            idx2ref[q0 + k] = r0 + k + 1
    ident = np.mean([ref[idx2ref[i] - 1] == seq[i] for i in idx2ref if seq[i] != "-"])
    print(gene, info["pdb_id"], info["chain"], "chain len", len(seq), "mapped", len(idx2ref), "identity %.3f" % ident, flush=True)
    if ident < 0.8:
        print("  skip (low identity)"); continue
    for mu, d in preds:
        rp = idx2ref.get(mu.position)
        if rp:
            rows.append((gene, rp, mu.wildtype, mu.mutation, d))
out = pd.DataFrame(rows, columns=["gene", "ref_pos", "wt", "mt", "ddG_pred"])
p = ROOT / "data" / "processed" / "thermompnn_ssm.csv"; out.to_csv(p, index=False); print("saved", p, out.shape)
