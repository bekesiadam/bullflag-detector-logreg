#!/bin/bash
set -e

echo "=== Bullflag detector pipeline started ==="

echo "[1/3] Data processing"
python src/01_data_processing.py --data_dir /app/data --out_dir /app/output

echo "[2/3] Training"
python src/02_train.py --model logreg

echo "[3/3] Evaluation"
python src/03_evaluation.py

echo "=== Pipeline finished successfully ==="
