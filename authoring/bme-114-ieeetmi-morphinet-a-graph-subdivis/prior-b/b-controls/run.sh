#!/bin/bash
set -eu
base=$(realpath "$(dirname "$0")")
task=$(realpath "$base/../../../tasks/$(basename "$(dirname "$base")")")
docker run --rm --network none --cpus 2 --memory 3g -v "$task/environment:/base:ro" -v "$task/tests:/tests:ro" -v "$base/$1:/control" -w /workspace bmebench-base-physics-robotics:arm64 bash -ec '
cp -r /base/. .
if [ -f /control/networks.py ]; then cp /control/*.py model/; fi
if [ -f /control/driver.py ]; then cp /control/driver.py .; fi
/tests/test.sh
cp /logs/verifier/* /control/
cat /control/reward.txt
tail -23 /control/results.json'
