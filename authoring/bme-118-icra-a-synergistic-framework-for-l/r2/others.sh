#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
run(){
    PAIR="$1" ./run2.sh "$2" "$3$n" "${4:-}" > "r2/$3$n.log"
}
n=$1
seed=$(cat "r2/validation$n.seed")
bash validate2.sh "$n" >"r2/check$n.log" 2>&1 &
(run 2,3 nop nop && run 2,3 r2_short short) &
(run 4,5 standalone_bypass bypass && run 4,5 r2_cold cold) &
(run 14,15 decoupled_or_static static && run 14,15 oracle devrepeat) &
wait
run 8,9 oracle freshrepeat "$seed" &
run 16,17 strong_competent_baseline strongfresh "$seed" &
wait
