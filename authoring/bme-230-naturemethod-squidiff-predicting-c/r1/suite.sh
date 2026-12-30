#!/bin/bash
set -eu
cd "$(dirname "$0")"
for run in "$@"; do
  mode=$run; data=dev
  case "$run" in
    dev*) mode=oracle;;
    fresh*) mode=oracle; data=fresh;;
  esac
  ./run.sh "$mode" "$data" > "logs/$run.log"
  grep -E '^wall | > 1.3|meter error|worker exited|grader exited' "logs/$run.log"
done
