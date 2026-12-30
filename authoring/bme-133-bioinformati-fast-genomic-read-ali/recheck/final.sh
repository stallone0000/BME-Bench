#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")/.." && pwd)
cd "$a"
id=${a##*/}
t=$a/../../tasks/$id
docker build -t bmebench-a-$id:dev "$t/environment" > recheck/build.log 2>&1
for s in dev fresh; do (for r in 1 2; do f="$t/tests/panels.py"; if [ "$s" = fresh ]; then f="$a/recheck/fresh.py"; fi; bash recheck/run.sh "$s$r" oracle "$f" > "recheck/$s$r.txt"; done) & done
bash recheck/harbor.sh > recheck/harbor.log 2>&1 &
bash recheck/replay.sh &
for group in "nop standalone_bypass decoupled_or_static" "adaptive retuned" "strong_competent_baseline mass93"; do (for m in $group; do bash recheck/run.sh "$m" "$m" > "recheck/$m.txt"; done) & done
wait
