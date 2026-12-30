#!/bin/bash
set -euo pipefail
r=$(dirname "$(realpath "$0")")
"$r/run.sh" oracle dev2 & p1=$!
"$r/run.sh" oracle fresh2 "$(cat "$r/fresh.seed")" & p2=$!
wait "$p1"; wait "$p2"
python3 "$r/audit.py"
python3 "$r/verify.py"
