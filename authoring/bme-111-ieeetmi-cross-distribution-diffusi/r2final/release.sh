#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p calibration
for dir in dev1 dev2 fresh1 fresh2 unseen1 nop standalone_bypass decoupled_or_static strong_competent_baseline tv_feedback; do
    test -r "$dir/verifier/results.json" && test -s "$dir/run.log" || { echo "$dir is still running"; exit 1; }
done
cp -p freeze.sha256 prepare.py build-final.log calibration/
mv dev[12] fresh[12] unseen[12] nop standalone_bypass decoupled_or_static strong_competent_baseline tv_feedback calibration/
python3 set_limits.py "$@"
bash gate.sh
