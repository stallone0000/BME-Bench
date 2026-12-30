#!/bin/bash
set -eu
cd "$(dirname "$0")"
task=../../../tasks/bme-107-icra-ms-rppg-multi-spectral-state
for variant in "$@"; do
mkdir -p "$variant"
docker run --rm --network none --cpus 2 --memory 4g -v "$PWD/$task/environment:/source:ro" -v "$PWD/$task/tests:/tests:ro" -v "$PWD:/controls:ro" -v "$PWD/$variant:/logs/verifier" -w /workspace bmebench-base-neuro-signal:arm64 bash -ec '
cp /source/* .
python3 /controls/install.py "$1"
bash /tests/test.sh
cat /logs/verifier/reward.txt' _ "$variant"
done
