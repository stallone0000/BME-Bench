#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
oracle_pair(){
    ./run.sh oracle final/"$1"-1 "$2"
    ./run.sh oracle final/"$1"-2 "$2"
}
oracle_pair dev '' &
p1=$!
oracle_pair validation "$(cat unseen.seed)" &
p2=$!
oracle_pair stress 2242913000,33037157 &
p3=$!
( ./run.sh r0_winner final/r0_winner; ./run.sh nop final/nop ) &
p4=$!
( ./run.sh strong_competent_baseline final/strong_competent_baseline; ./run.sh decoupled_or_static final/decoupled_or_static ) &
p5=$!
./run.sh standalone_bypass final/standalone_bypass
for p in "$p1" "$p2" "$p3" "$p4" "$p5"; do wait "$p"; done
