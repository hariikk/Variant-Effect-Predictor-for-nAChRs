#!/usr/bin/env bash
# One-command environment setup for VEP-nAChR2 (Linux / macOS).
#
#   ./setup.sh              # create .venv and install everything
#   ./setup.sh --cpu        # force CPU-only torch (smaller download)
#   PYTHON=python3.11 ./setup.sh
#
set -euo pipefail

cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
CPU_ONLY=0
[[ "${1:-}" == "--cpu" ]] && CPU_ONLY=1

echo "==> Python: $($PY --version)"
$PY -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate

python -m pip install --upgrade pip wheel setuptools

if [[ "$CPU_ONLY" == "1" ]]; then
  echo "==> Installing CPU-only PyTorch"
  pip install torch --index-url https://download.pytorch.org/whl/cpu
fi

echo "==> Installing requirements"
pip install -r "VEP Nachr2/requirements.txt"

echo "==> Installing the package (editable)"
pip install -e "VEP Nachr2"

echo "==> Verifying environment"
python "VEP Nachr2/scripts/check_env.py"

echo
echo "Done. Activate with:  source .venv/bin/activate"
