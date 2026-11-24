#!/usr/bin/env bash
#SBATCH --job-name=vep-allmodels
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm-%j.out
#SBATCH --gres=gpu:1
#
# Adjust --partition / --account / --gres for your cluster, then:
#   sbatch run_allmodels.sbatch
#
# Use --gres=gpu:1 only if the node has a GPU; ESM-2 extraction is much
# faster with one, but everything works CPU-only.

set -euo pipefail
cd "$(dirname "$0")"

# Activate the project venv (created by setup.sh or manually).
if [[ -f "../.venv/bin/activate" ]]; then
    source "../.venv/bin/activate"
fi

export VEP_N_JOBS="${SLURM_CPUS_PER_TASK:-8}"
export OMP_NUM_THREADS="$VEP_N_JOBS"
export MKL_NUM_THREADS="$VEP_N_JOBS"
export TORCH_HOME="${TORCH_HOME:-$HOME/.cache/torch}"

bash run_allmodels.sh
