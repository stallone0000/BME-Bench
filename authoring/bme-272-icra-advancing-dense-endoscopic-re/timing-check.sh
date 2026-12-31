#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
d=runs/r1/verified
while ! test -s "$d/fresh1.json"; do sleep 5; done
./run-r1.sh oracle > "$d/dev_timing.json" 2>"$d/dev_timing.log"
cat "$d/dev_timing.log"
