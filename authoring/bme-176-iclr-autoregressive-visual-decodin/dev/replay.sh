#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
id=$(basename "$PWD")
python3 a-controls/r1_winner/check.py
export TESTS=$(realpath "../../easy-pool/${id}__round-1/tests")
./docker.sh '/controls/r1_winner/run.sh; /tests/test.sh; cat /logs/verifier/results.json' >dev/replay.log
