#!/usr/bin/env bash
# Run the current experiment suite: gene-identity (Run 32),
# family + GO (Runs 41/42), tissue + PPI (Run 45).
#
#   bash run_allmodels.sh
#   MODELS="random_forest catboost" bash run_allmodels.sh
#   SEEDS=5 TRIALS=10 bash run_allmodels.sh
#
set -euo pipefail
cd "$(dirname "$0")"

MODELS="${MODELS:-logistic_regression svm_rbf svm_linear random_forest lightgbm knn mlp gaussian_nb xgboost catboost}"
SEEDS="${SEEDS:-10}"
TRIALS="${TRIALS:-15}"

mkdir -p logs

echo "==> Run 32: gene-identity drop"
python -u scripts/run_xxxii_gene_identity.py \
    --n-seeds "$SEEDS" --n-trials "$TRIALS" --models $MODELS

echo "==> Runs 41/42: family split + GO features"
python -u scripts/run_family_and_go.py \
    --mode both --n-seeds "$SEEDS" --n-trials "$TRIALS" --models $MODELS

echo "==> Run 45: tissue expression + PPI"
python -u scripts/run_tissue_ppi.py \
    --n-seeds "$SEEDS" --n-trials "$TRIALS" --models $MODELS

echo "==> Done. Results in results/{gene_identity_drop,family_go,tissue_ppi}/"
