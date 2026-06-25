#!/usr/bin/env bash
# Multi-variant trainer template. One CSV → N models, each trained on a
# different feature subset via --drop. The variant partition is the only
# project-specific bit here — edit the drop lists, then run.
#
# Usage: bash scripts/train_all.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TRAIN="$SCRIPT_DIR/../python/train_lgb.py"

CSV="${CSV:-data/training.csv}"
OUT_DIR="${OUT_DIR:-data}"

# Example: split features into "tech" (no macro/sentiment) and "human"
# (macro/sentiment only, no per-row tech). Replace with your own partition.
TECH_DROP="macro_a,macro_b,sentiment_x,sentiment_y"
HUMAN_DROP="tech_a,tech_b,tech_c"

mkdir -p "$OUT_DIR"

echo "=== combined ==="
python3 "$TRAIN" --csv "$CSV" --out "$OUT_DIR/model.json"

echo "=== tech ==="
python3 "$TRAIN" --csv "$CSV" --out "$OUT_DIR/model_tech.json" --drop "$TECH_DROP"

echo "=== human ==="
python3 "$TRAIN" --csv "$CSV" --out "$OUT_DIR/model_human.json" --drop "$HUMAN_DROP"
