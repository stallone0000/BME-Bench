#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
fresh=$(cat validation.seed)
for run in dev1 dev2 fresh1 fresh2; do
    seed=""
    if [[ $run = fresh* ]]; then seed=$fresh; fi
    bash trial.sh oracle "$run" "$seed" &
done
bash trial.sh strong_competent_baseline strong_competent_baseline &
for ctl in nop standalone_bypass decoupled_or_static r0_winner; do
    bash trial.sh "$ctl" "$ctl"
done
wait
