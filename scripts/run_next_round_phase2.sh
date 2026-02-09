#!/usr/bin/env bash
set -euo pipefail

# Run next-round Phase2 experiments using existing full Phase1 DBs.

ROOT="/Users/apple/Documents/Python_projects/2026/transformerlens_medgemma"
cd "$ROOT"

echo "[1/2] Run Phase2 config A (HCE-focused)"
python run_experiment.py phase2 \
  --pt-model models/medgemma-4b-pt \
  --it-model models/medgemma-4b-it \
  --data data/medqa_us_test.jsonl \
  --pt-db outputs/phase1/pt.db \
  --it-db outputs/phase1/it.db \
  --output-db outputs/phase2/causal_r2_hcefocus.db \
  --n-hce 200 --n-correct 40 --n-boundary 6 --top-k 20

echo "[2/2] Run Phase2 config B (Balanced control)"
python run_experiment.py phase2 \
  --pt-model models/medgemma-4b-pt \
  --it-model models/medgemma-4b-it \
  --data data/medqa_us_test.jsonl \
  --pt-db outputs/phase1/pt.db \
  --it-db outputs/phase1/it.db \
  --output-db outputs/phase2/causal_r2_balanced.db \
  --n-hce 120 --n-correct 120 --n-boundary 6 --top-k 20

echo "Done. Outputs:"
echo "  outputs/phase2/causal_r2_hcefocus.db"
echo "  outputs/phase2/causal_r2_balanced.db"
