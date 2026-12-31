#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$PWD")
task=$(realpath "../../tasks/$id")
for f in runs-r2/{core_dev,core_cal2,core_cal3,core_cal4}/results.json; do
    test -s "$f"
done
python3 -B freeze_core.py > core_calibration.log
./build.sh > build.log 2>&1
python3 -B audit.py
sha256sum "$task"/{environment/CONTRACT.md,tests/run_verifier.py,solution/*} > freeze-r2.sha256
python3 -c 'import secrets; print(secrets.randbits(32))' | tee validation.seed
./run.sh r1_winner r1_winner
