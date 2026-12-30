#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p repair/release
for c in "$@"; do
    case "$c" in
    dev) agent=oracle; offset=0; repeat=2;;
    new) agent=oracle; offset=$(cat repair/new-offset); repeat=2;;
    *) agent=$c; offset=0; repeat=1;;
    esac
    for ((i=1;i<=repeat;i++)); do
        out="repair/release/$c"
        if [ "$repeat" = 2 ]; then out="$out$i"; fi
        ./run.sh "$agent" "$offset" >"$out.json" 2>"$out.log"
        python3 repair/display.py "$out.json"
    done
done
