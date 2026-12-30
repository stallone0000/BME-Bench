#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-158-miccai-digs-dynamic-cbct-reconstru
t="$(realpath "../../../tasks/$id")"
python3 freeze.py
python3 public_audit.py
sha256sum "$t/solution/solve.sh" "$t/tests/"* "$t/environment/CONTRACT.md" ../PUBLIC-HANDOFF.md limits.json > frozen.sha256
date -u > frozen.time
docker build -t "bmebench-a-$id:r2" "$t/environment" > release-build.log 2>&1
python3 cohort.py holdback
python3 noise_draw.py
./run.sh strong_competent_baseline locked
