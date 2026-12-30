#!/bin/bash
set -eu
cd "$(dirname "$0")"
for run in "$@"; do
  bash check.sh oracle "${run%?}" >"logs/$run.log" 2>&1
  tail -n 8 "logs/$run.log"
done
