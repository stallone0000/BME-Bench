#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
do_suite(){
 for num in 1 2; do ./run oracle "$2" > "$1$num.log" 2>&1; tail -3 "$1$num.log" |cut -c1-90; done
}
do_controls(){
 for name in nop standalone_bypass decoupled_or_static strong_competent_baseline; do
  ./run "$name" > "$name.log" 2>&1
  tail -3 "$name.log"|cut -c1-90
 done
}
do_suite oracle dev &
p1=$!
do_controls &
p2=$!
sleep 12
do_suite holdout "$(cat holdout.seed)"
wait "$p1"
wait "$p2"
