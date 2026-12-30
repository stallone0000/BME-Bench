#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-123-ieeetmc-radarode-an-ode-embedded-d
task="$PWD/../../../tasks/$id"
mkdir -p smooth
sed '/if m: p=np.clip/a\            p=.72*np.sin(.29*m+phase)' "$task/tests/signals.py" >smooth/signals.py
docker run --rm --cpus 2 --memory 4096m --network none -v "$task/tests:/tests:ro" -v "$PWD/smooth/signals.py:/tests/signals.py:ro" -v "$task/solution:/solution:ro" -v "$PWD/smooth:/logs/verifier" bmebench-b-$id:verify bash -c 'bash /solution/solve.sh && /tests/test.sh' >smooth/out 2>&1
