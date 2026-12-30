#!/bin/bash
set -eu
for n in "$@"; do
  name=$n
  seed=72819513
  case $n in
     dev*) name=oracle ;;
     fresh*) name=oracle; seed=$(cat "$A/unseen.seed") ;;
  esac
  bash "$A/trial.sh" "$name" "$seed" > "$A/$n.final.log" 2>&1
  echo "$n"
  tail -8 "$A/$n.final.log"
done
