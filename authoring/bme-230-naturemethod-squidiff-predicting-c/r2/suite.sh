#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for run in "$@"; do
  mode=$run
  data=dev
  case "$run" in
    dev*) mode=oracle;;
    fresh*) mode=oracle; data=fresh;;
  esac
  echo "$run"
  ./run.sh "$mode" "$data" > "logs/$run.log" 2>&1
  grep '^wall ' "logs/$run.log"
done
