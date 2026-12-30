#!/bin/bash
set -eu
id=bme-121-biomechanics-a-biphasic-modeling-f
b=$PWD/authoring/$id/b-controls/current
mkdir -p "$b/$1"
docker run --rm --network none --memory 4g --cpus 2 -v "$PWD/tasks/$id/tests:/source:ro" -v "$b:/controls:ro" -v "$b/$1:/logs" bmebench-b-$id:verify bash -ec '
cp -r /source /tests
if test -f /controls/$1.py; then cp /controls/$1.py fit.py; fi
if test -f /controls/$1.cpp; then cp /controls/$1.cpp src/NewtonSolver/NewtonSolver.cpp; fi
/tests/test.sh
chmod -R a+rX /logs/verifier
' _ "$1"
