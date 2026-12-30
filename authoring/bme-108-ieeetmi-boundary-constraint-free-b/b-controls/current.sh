#!/bin/bash
set -eu
id=bme-108-ieeetmi-boundary-constraint-free-b
b=$PWD/authoring/$id/b-controls
t=$PWD/tasks/$id
mkdir -p "$b/current/$1/logs"
docker run --rm --network none --cpus 2 -m 3g -v "$t/tests:/tests:ro" -v "$t/environment:/starter:ro" -v "$b/$1:/control:ro" -v "$b/current/$1/logs:/logs" bmebench-base-physics-robotics:arm64 bash -ec '
mkdir -p /workspace
cp -R /starter/. /workspace/
cd /workspace
if test -f /control/standalone.cpp; then
 g++ -static /control/standalone.cpp -o register
else
 cp /control/*.cpp src/
fi
/tests/test.sh
cat /logs/verifier/reward.txt'
