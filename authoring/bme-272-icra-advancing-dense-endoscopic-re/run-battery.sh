#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
dest=runs/r1/verified
mkdir -p "$dest"
run_case() {
    local label=$1
    shift
    ./run-r1.sh "$@" > "$dest/$label.json" 2> "$dest/$label.log"
    cat "$dest/$label.log"
    python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["reward"]==int(sys.argv[2]=="oracle") and "F00_harness" not in r["families"]' "$dest/$label.json" "$1"
}
case "$1" in
   winner) run_case r0_winner r0_winner ;;
   oracles)
     run_case dev1 oracle
     run_case fresh1 oracle "$(cat runs/r1/final.seed)"
     run_case dev2 oracle
     run_case fresh2 oracle "$(cat runs/r1/final.seed)" ;;
   controls)
     for name in strong_competent_baseline decoupled_or_static standalone_bypass nop uniform_exposure; do
       run_case "$name" "$name"
     done ;;
esac
