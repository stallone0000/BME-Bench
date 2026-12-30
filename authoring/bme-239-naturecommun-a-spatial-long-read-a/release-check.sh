#!/bin/bash
set -eu
cd "$(dirname "$0")"
for suite in dev measure_blind; do
  while docker ps --filter name=sql-tag-oracle-$suite- -q | grep -q .; do sleep 4; done
  (for n in 1 2; do ./run.sh oracle "$suite" >release/$suite$n 2>&1; done)&
done
for pair in "strong_competent_baseline nop" "decoupled_or_static standalone_bypass"; do
  while (( $(docker ps --filter name=sql-tag- -q |wc -l) >= 4 )); do sleep 5; done
  (for ctrl in $pair; do ./run.sh "$ctrl" >"release/$ctrl" 2>&1; done)&
  sleep 2
done
wait
tail -n 6 release/*
