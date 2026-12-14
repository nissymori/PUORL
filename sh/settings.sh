# The 26 data settings of the experiments: shift, environment, positive (target) and negative (source) data quality.
SETTINGS=()
for shift in body_mass mixture; do
  for env in hopper halfcheetah walker2d; do
    for q in "medium_expert random" "medium_expert medium_expert" "medium medium" "medium random"; do
      SETTINGS+=("$shift $env $q")
    done
  done
done
SETTINGS+=("halfcheetah_vs_walker2d halfcheetah medium_expert random")
SETTINGS+=("halfcheetah_vs_walker2d halfcheetah medium_expert medium_expert")
