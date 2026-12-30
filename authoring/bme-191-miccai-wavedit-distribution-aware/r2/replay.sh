#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
SUITE=prior ./docker.sh '
cp /prior/*.py /prior/CONTRACT.md /workspace/
bash /controls/r1_winner.sh
bash /tests/test.sh
cat /logs/verifier/results.json
cat /logs/verifier/reward.txt >&2
' > ../records/r2/prior-replay.json 2> ../records/r2/prior-replay.log
grep -Fx 1.0 ../records/r2/prior-replay.log
