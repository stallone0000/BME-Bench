#!/bin/bash
set -eu
cd "$(dirname "$0")"
task=../../../tasks/bme-114-ieeetmi-morphinet-a-graph-subdivis
mkdir -p "$1"
docker run --rm --network none --cpus=2 --memory=4g -v "$PWD/$task:/payload:ro" -v "$PWD/$1:/control:ro" -v "$PWD/$1:/logs/verifier" bmebench-base-physics-robotics:arm64 bash -ec '
cp -r /payload/environment/. /workspace/
cp -r /payload/tests /tests
if [ -f /control/predict.py ]; then cp /control/predict.py /workspace/; python3 /workspace/predict.py; fi
if [ -f /control/networks.py ]; then cp /control/*.py /workspace/model/; fi
/tests/test.sh'
cat "$1/reward.txt"
