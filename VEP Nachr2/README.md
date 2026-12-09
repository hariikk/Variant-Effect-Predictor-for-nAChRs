# VEP-nAChR2

A machine-learning **variant effect predictor for nicotinic acetylcholine
receptors (nAChRs)**: given a missense variant in one of 16 human nAChR genes,
predict whether it causes **gain of function (GOF)**, **loss of function (LOF)**,
or **no net effect (NNE)**.

Most VEP tools predict *pathogenicity*; this project predicts the **direction of
effect**, which is a different and much less explored axis.

---

## Quick start

### Linux / macOS

```bash
./setup.sh              # creates .venv, installs everything, verifies
source .venv/bin/activate
```

CPU-only machine (avoids a large CUDA download):

```bash
./setup.sh --cpu
```

### Windows (PowerShell)

```powershell
.\setup.ps1
.\.venv\Scripts\Activate.ps1
```

### Manual

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# optional: CPU-only torch
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -r "VEP Nachr2/requirements.txt"
pip install -e "VEP Nachr2"

python "VEP Nachr2/scripts/check_env.py"
```

`check_env.py` verifies every required package, every data file, CUDA
availability, and that the dataset loads. It exits non-zero if something is
missing.

### Troubleshooting

**`ensurepip is not available`** when creating the venv (Debian/Ubuntu without
`python3-venv`):

```bash
sudo apt install python3.12-venv     # match your python3 version
```

No sudo, or **`externally-managed-environment`** (PEP 668) blocks `pip --user`:

```bash
python3 -m venv --without-pip .venv
source .venv/bin/activate
curl -sS https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
python /tmp/get-pip.py
pip install -r "VEP Nachr2/requirements.txt"
pip install -e "VEP Nachr2"
```

Alternative without sudo — `uv`:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv .venv && source .venv/bin/activate
uv pip install -r "VEP Nachr2/requirements.txt"
uv pip install -e "VEP Nachr2"
```

`setup.sh` tries the `--without-pip` bootstrap and `uv` automatically. Conda
users can use `environment.yml` instead of a venv. Do **not** use
`pip --break-system-packages` — it can break the system Python.

---

## Hardware

| task | CPU | GPU |
|---|---|---|
| feature extraction (incl. ESM-2) | works, slow | **much faster** |
| classical models (RF, XGBoost, CatBoost, …) | **required** — scikit-learn has no GPU path | not used |
| LoRA fine-tuning (`run_lora_finetune.py`) | possible, very slow | **required in practice** |

ESM-2 weights (~600 MB) download automatically on first use and are cached in
`~/.cache/torch/hub/checkpoints`. On a cluster, point `TORCH_HOME` at persistent
storage so each node does not re-download them.

**Without `torch` + `fair-esm`, the ESM-2 features are silently zero-filled**,
which changes results. `check_env.py` catches this.

---

## Cluster

1. Clone the repo (all data files are tracked in git).
2. Run the same setup:

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r "VEP Nachr2/requirements.txt"
pip install -e "VEP Nachr2"
python "VEP Nachr2/scripts/check_env.py"
```

3. Use a scheduler (SLURM example):

```bash
#!/usr/bin/env bash
#SBATCH --job-name=vep-allmodels
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/slurm-%j.out

source .venv/bin/activate
cd "VEP Nachr2"
export VEP_N_JOBS=$SLURM_CPUS_PER_TASK
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
bash run_allmodels.sh
```

`VEP_N_JOBS` caps the tree-model thread count so independent runs can share a
node without oversubscribing.

**Network access:** feature extraction downloads ESM-2 weights; the tissue/PPI
experiment downloads STRING and Human Protein Atlas data (~30 MB, cached in
`results/functional_gene/`). On offline compute nodes, run those once on the
login node first.

---

## Reproducibility

Dependencies are declared in two places:

- `pyproject.toml` — package metadata + optional extras (`.[all]`)
- `requirements.txt` — flat install list for people not using the package

For an exact, bit-for-bit environment (recommended for a thesis), pin after a
successful install:

```bash
pip freeze > requirements-lock.txt
```

Extras:

| extra | contents |
|---|---|
| `.[tree]` | XGBoost + CatBoost |
| `.[imbalance]` | imbalanced-learn |
| `.[esm]` | torch + fair-esm |
| `.[lora]` | torch + transformers + peft + accelerate |
| `.[notebook]` | Jupyter, matplotlib, seaborn |
| `.[all]` | everything above |

---

## Running experiments

All experiment scripts live in `scripts/` and write results under `results/`.
Examples:

```bash
# main pipeline
python scripts/run_experiment.py --test
python scripts/run_experiment.py --full

# current experiment suite (all models)
bash run_allmodels.sh

# individual studies
python scripts/run_xxxii_gene_identity.py --n-seeds 10 --n-trials 15
python scripts/run_family_and_go.py --mode both --n-seeds 10 --n-trials 15
python scripts/run_tissue_ppi.py --n-seeds 10 --n-trials 15
python scripts/run_lora_finetune.py --task single
python scripts/run_splice_audit.py
```

Results are written as CSV/JSON under `results/<study>/`, and the narrative
write-up lives in `results.ipynb`.

---

## Data

| path | contents |
|---|---|
| `data/raw/final_mapped.csv` | canonical model input (human-numbered positions) |
| `data/raw/final_mapped.xlsx` | same, XLSX mirror |
| `data/raw/alphamissense/` | precomputed AlphaMissense scores for the 16 genes |
| `data/raw/reference_sequences/` | canonical FASTA per gene + mouse/rat→human maps |
| `data/raw/structure_files/` | PDB / CIF / DSSP structures (experimental + AlphaFold) |

Curated source workbooks and the cleaning pipeline live in `../data_curation/`.
