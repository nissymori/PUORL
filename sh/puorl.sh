#!/bin/bash
# Ours (pu), OLP (only_p), Sharing-All and Oracle with TD3+BC (labeled ratio 0.01 and 0.03) and IQL (0.01).
# Run sh/classifier.sh first.
set -e
cd "$(dirname "$0")/.."
source sh/settings.sh
for run in "td3bc 0.01" "td3bc 0.03" "iql 0.01"; do
  read -r algorithm labeled_ratio <<< "$run"
  for s in "${SETTINGS[@]}"; do
    read -r shift env pq nq <<< "$s"
    for method in pu only_p sharing_all; do
      python -m src.puorl.offlinerl.train --config_path="config/$algorithm.yaml" --method="$method" --env_name="$env" \
        --data.shift="$shift" --data.positive_data_quality="$pq" --data.negative_data_quality="$nq" \
        --data.labeled_ratio="$labeled_ratio"
    done
  done
done
# Oracle trains on the target-domain data only: one run per environment and target data quality.
for algorithm in td3bc iql; do
  for env in hopper halfcheetah walker2d; do
    for pq in medium_expert medium; do
      python -m src.puorl.offlinerl.train --config_path="config/$algorithm.yaml" --method=oracle --env_name="$env" \
        --data.shift=body_mass --data.positive_data_quality="$pq"
    done
  done
done
