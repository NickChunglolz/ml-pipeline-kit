#!/usr/bin/env bash
# Hyperparameter sweep. Writes each candidate model to /tmp/sweep_$i.json and
# prints cv_auc_mean. Pick the winner; plug those flags into train_all.sh.
#
# Edit `configs` to taste. Each run is ~3-5 min on ~1M rows.
#
# Usage: CSV=path/to/data.csv bash scripts/sweep_lgb.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TRAIN="$SCRIPT_DIR/../python/train_lgb.py"

CSV="${CSV:-data/training.csv}"
if [[ ! -f "$CSV" ]]; then
  echo "CSV not found at $CSV — set CSV=... env var" >&2
  exit 1
fi

configs=(
  "baseline            : --num-leaves 31  --learning-rate 0.05 --min-data-in-leaf 50  --n-estimators 200"
  "wider+more          : --num-leaves 63  --learning-rate 0.05 --min-data-in-leaf 100 --n-estimators 300"
  "slow+long           : --num-leaves 31  --learning-rate 0.03 --min-data-in-leaf 200 --n-estimators 500"
  "regularized         : --num-leaves 63  --learning-rate 0.03 --min-data-in-leaf 200 --n-estimators 500 --reg-lambda 1.0"
  "feature-subsample   : --num-leaves 31  --learning-rate 0.05 --min-data-in-leaf 100 --n-estimators 300 --feature-fraction 0.8"
  "deep+heavy-min-leaf : --num-leaves 127 --learning-rate 0.03 --min-data-in-leaf 500 --n-estimators 500"
)

for i in "${!configs[@]}"; do
  name="${configs[$i]%%:*}"
  args="${configs[$i]#*:}"
  out="/tmp/sweep_${i}.json"
  echo "=== [$i] $name ==="
  echo "    args: $args"
  python3 "$TRAIN" --csv "$CSV" --out "$out" $args 2>&1 | tail -8
  auc=$(python3 -c "import json; print(json.load(open('$out'))['cv_auc_mean'])")
  echo "    >>> mean AUC: $auc"
  echo
done

echo "=== summary ==="
for i in "${!configs[@]}"; do
  name="${configs[$i]%%:*}"
  out="/tmp/sweep_${i}.json"
  auc=$(python3 -c "import json; print(json.load(open('$out'))['cv_auc_mean'])")
  printf "[%d] %-22s AUC=%s\n" "$i" "$name" "$auc"
done | sort -t= -k2 -r
