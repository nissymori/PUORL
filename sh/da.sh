#!/bin/bash
# DARA and IGDF with TD3+BC (labeled ratio 0.01 and 0.03) and IQL (0.01).
set -e
cd "$(dirname "$0")/.."
source sh/settings.sh
for run in "td3bc 0.01" "td3bc 0.03" "iql 0.01"; do
  read -r algorithm labeled_ratio <<< "$run"
  for s in "${SETTINGS[@]}"; do
    read -r shift env pq nq <<< "$s"
    xi=0.25
    if [ "$env" = walker2d ]; then xi=0.75; fi
    for method in dara igdf; do
      python -m src.da.train --config_path="config/$algorithm.yaml" --method="$method" --env_name="$env" \
        --data.shift="$shift" --data.positive_data_quality="$pq" --data.negative_data_quality="$nq" \
        --data.labeled_ratio="$labeled_ratio" --igdf.xi="$xi"
    done
  done
done
