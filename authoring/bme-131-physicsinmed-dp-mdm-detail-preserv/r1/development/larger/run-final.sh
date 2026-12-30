#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
run_control(){
    ./run.sh "$1" final/"$1"
}
oracle_pair(){
    ./run.sh oracle final/"$1"-1 "$2"
    ./run.sh oracle final/"$1"-2 "$2"
}
( run_control r0_winner; run_control nop ) &
p1=$!
( run_control strong_competent_baseline; run_control decoupled_or_static; run_control standalone_bypass ) &
p2=$!
 ( oracle_pair dev ""; oracle_pair blind 3347227629 ) &
p3=$!
( oracle_pair validation 2242913000; oracle_pair second 33037157 ) &
p4=$!
for p in "$p1" "$p2" "$p3" "$p4"; do wait "$p"; done
