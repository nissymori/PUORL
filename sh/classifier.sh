#!/bin/bash
# PU classifiers of all settings, saved in params/classifier/ (used by the method pu).
set -e
cd "$(dirname "$0")/.."
source sh/settings.sh
for labeled_ratio in 0.01 0.03; do
  for s in "${SETTINGS[@]}"; do
    read -r shift env pq nq <<< "$s"
    python -m src.puorl.classifier.train --config_path=config/classifier.yaml --env_name="$env" \
      --data.shift="$shift" --data.positive_data_quality="$pq" --data.negative_data_quality="$nq" \
      --data.labeled_ratio="$labeled_ratio"
  done
done
