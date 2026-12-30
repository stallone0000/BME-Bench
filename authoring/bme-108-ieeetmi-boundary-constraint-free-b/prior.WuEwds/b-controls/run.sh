#!/bin/bash
set -eu
cd "$(dirname "$0")"
t=../../../tasks/bme-108-ieeetmi-boundary-constraint-free-b
mkdir -p "$1"
docker run --rm --network none --memory 3g --cpus 2 -v "$PWD/$t":/task:ro -v "$PWD/$1":/out bmebench-base-physics-robotics:arm64 bash -ec '
mkdir -p /workspace; cp -r /task/environment/. /workspace/
cp -r /task/tests /tests
if test -f /out/prepare.sh; then bash /out/prepare.sh; fi
bash /tests/test.sh
cp /logs/verifier/* /out/
cat /out/reward.txt'
