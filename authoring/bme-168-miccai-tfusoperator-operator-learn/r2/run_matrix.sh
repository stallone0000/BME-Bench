#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
seed=$(cat "$1.seed")
declare -a jobs=()
launch_trial() { bash trial.sh "$@" & jobs+=("$!"); }
launch_trial oracle fresh1 "$seed"
launch_trial oracle dev1
launch_trial r1_winner r1_winner
launch_trial strong_competent_baseline strong_competent_baseline
bash smoke.sh > smoke.log 2>&1
for name in nop standalone_bypass; do bash trial.sh "$name" "$name"; done
for idx in 0 1 2 3; do wait "${jobs[$idx]}"; done
python3 check_results.py dev1 fresh1
python3 -B - <<'PY'
from check_results import *
for lab in ('dev1','fresh1'):
    assert reward(lab)==1.0 and len(margins(lab))==30 and all(15<=x<=24 for _,x in margins(lab)),lab
PY
jobs=()
launch_trial oracle fresh2 "$seed"
launch_trial oracle dev2
launch_trial local_unwrap local_unwrap
launch_trial decoupled_or_static decoupled_or_static
for job in "${jobs[@]}"; do wait "$job"; done
python3 -B -c 'from check_results import verify; import sys; verify(sys.argv[1])' "$1"
