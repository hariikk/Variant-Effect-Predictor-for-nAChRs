# One-command environment setup for VEP-nAChR2 (Windows PowerShell).
#
#   .\setup.ps1
#   .\setup.ps1 -Cpu        # force CPU-only torch
#
param(
    [switch]$Cpu
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$python = if ($env:PYTHON) { $env:PYTHON } else { "python" }
Write-Host "==> Using $python" -ForegroundColor Cyan

& $python -m venv .venv
$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

& $venvPy -m pip install --upgrade pip wheel setuptools

if ($Cpu) {
    Write-Host "==> Installing CPU-only PyTorch" -ForegroundColor Cyan
    & $venvPy -m pip install torch --index-url https://download.pytorch.org/whl/cpu
}

Write-Host "==> Installing requirements" -ForegroundColor Cyan
& $venvPy -m pip install -r "VEP Nachr2\requirements.txt"

Write-Host "==> Installing the package (editable)" -ForegroundColor Cyan
& $venvPy -m pip install -e "VEP Nachr2"

Write-Host "==> Verifying environment" -ForegroundColor Cyan
& $venvPy "VEP Nachr2\scripts\check_env.py"

Write-Host ""
Write-Host "Done. Activate with:  .\.venv\Scripts\Activate.ps1" -ForegroundColor Green
