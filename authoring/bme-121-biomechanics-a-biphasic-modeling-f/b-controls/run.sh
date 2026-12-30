#!/bin/bash
set -eu
id=bme-121-biomechanics-a-biphasic-modeling-f
c=$PWD/authoring/$id/b-controls
tag=bmebench-b-$id:verify
mkdir -p "$c/$1"
args=()
if [[ $1 != nop ]]; then
 args=(-v "$c/$1.cpp:/workspace/src/NewtonSolver/NewtonSolver.cpp:ro" -v "$c/$1.py:/workspace/fit.py:ro")
fi
docker run --rm --network none --cpus 2 --memory 4g "${args[@]}" -v "$PWD/tasks/$id/tests:/hidden:ro" -v "$c/$1:/logs" "$tag" bash -c 'cp -r /hidden /tests && /tests/test.sh && cat /logs/verifier/reward.txt && chmod 755 /logs/verifier'
