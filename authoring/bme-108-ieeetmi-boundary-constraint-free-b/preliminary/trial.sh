#!/bin/bash
set -eu
id=bme-108-ieeetmi-boundary-constraint-free-b
root=$(cd "$(dirname "$0")"/../.. && pwd)
a="$root/authoring/$id"
t="$root/tasks/$id"
docker run --rm --memory=3g --cpus=2 --network none -v "$t/tests":/tests:ro -v "$t/solution":/solution:ro -v "$a/a-controls":/controls:ro -v "$a/trial.py":/trial.py:ro -e PYTHONDONTWRITEBYTECODE=1 bmebench-a-$id:dev bash -c "cp $1/{Model.h,Force*.cpp} src/ && make -j1 && PYTHONPATH=/tests python3 /trial.py"
