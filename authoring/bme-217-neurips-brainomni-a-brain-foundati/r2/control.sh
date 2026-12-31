#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
for control in "$@"; do
    ./verify.sh "$control" "$control"
    cp "$control.json" "../a-controls/$control/result.json"
    cp "$control.log" "../a-controls/$control/result.log"
    python3 stats.py "$control.json"
done
