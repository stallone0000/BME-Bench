#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$(dirname "$PWD")
t="$a/../../tasks/${a##*/}"
/data/shared/envs/harbor-bench/bin/python3 -B audit.py
/data/shared/envs/netbench-audit-scipy/bin/python3 -B check.py
(cd "$t"; find . -type f | sort | xargs sha256sum) > "$1.sha256"
./build.sh >"$1.build" 2>&1
