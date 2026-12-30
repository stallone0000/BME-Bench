#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
fresh=$(cat fresh.seed)
here=$PWD
id=$(basename "$(dirname "$PWD")")
(cd "../../../tasks/$id" && sha256sum --check "$here/freeze.sha256") > logs/freeze.log
group() {
 local jobs=() trial seed pid
 for trial in "$@"; do
   seed=
   if [[ $trial == *-fresh* ]]; then seed=$fresh; fi
   ./run.sh "$trial" "$seed" >/dev/null &
   jobs+=("$!")
 done
 for pid in "${jobs[@]}"; do wait "$pid"; done
}
group oracle-dev-gate oracle-fresh-gate
group r0_winner-gate strong_competent_baseline-gate
group decoupled_or_static-gate standalone_bypass-gate nop-gate
group oracle-dev-repeat oracle-fresh-repeat
group strong_competent_baseline-fresh decoupled_or_static-fresh
