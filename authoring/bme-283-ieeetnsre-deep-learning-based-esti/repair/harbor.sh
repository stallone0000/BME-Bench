#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
r=$PWD
id=$(basename "$(realpath ..)")
cd ../../..
/data/shared/envs/harbor-bench/bin/harbor run -e docker -p "tasks/$id" -a "$1" --jobs-dir "$r/jobs" --job-name "$2" --force-build > "$r/results/$2.harbor.log" 2>&1
cp "$r/jobs/$2"/*/verifier/results.json "$r/results/$2.json"
cat "$r/jobs/$2"/*/verifier/reward.txt
python3 "$r/read.py" "$r/results/$2.json"
