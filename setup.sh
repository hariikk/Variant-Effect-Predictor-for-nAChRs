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

# Create the venv. Several fallbacks, because locked-down Debian/Ubuntu images
# often lack ensurepip and block `pip --user` (PEP 668).
make_venv() {
  # 1) normal venv
  if $PY -m venv .venv 2>/dev/null; then
    return 0
  fi
  rm -rf .venv

  # 2) venv without pip + bootstrap via get-pip.py
  echo "==> ensurepip missing; creating venv without pip…"
  if $PY -m venv --without-pip .venv 2>/dev/null; then
    if command -v curl >/dev/null 2>&1; then
      curl -sS https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
    elif command -v wget >/dev/null 2>&1; then
      wget -q https://bootstrap.pypa.io/get-pip.py -O /tmp/get-pip.py
    else
      "$PY" - <<'PY'
import urllib.request
urllib.request.urlretrieve("https://bootstrap.pypa.io/get-pip.py", "/tmp/get-pip.py")
PY
    fi
    .venv/bin/python /tmp/get-pip.py
    return 0
  fi
  rm -rf .venv

  # 3) uv
  if command -v uv >/dev/null 2>&1; then
    echo "==> using uv"
    uv venv .venv
    return 0
  fi

  # 4) virtualenv (only works if it is already installed)
  if command -v virtualenv >/dev/null 2>&1; then
    echo "==> using virtualenv"
    virtualenv -p "$PY" .venv
    return 0
  fi

  return 1
}

if ! make_venv; then
  echo >&2
  echo "ERROR: could not create a virtual environment." >&2
  echo "Install one of these (no sudo needed for uv):" >&2
  echo "  curl -LsSf https://astral.sh/uv/install.sh | sh   # then re-run ./setup.sh" >&2
  echo "  or ask an admin for: sudo apt install python3.12-venv" >&2
  echo "  or use conda: conda env create -f 'VEP Nachr2/environment.yml'" >&2
  exit 1
fi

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
