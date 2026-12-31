#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/..
mkdir -p r1/final
for case in "$@"; do
    model=$case
    seed=dev
    case "$case" in
      val-*) seed=${case#val-}; model=oracle ;;
      repeat) model=oracle ;;
    esac
    ./run "$model" "$seed" >"r1/final/$case.json" 2>"r1/final/$case.log"
    cat "r1/final/$case.log"
    python3 summary.py "r1/final/$case.json"
done
