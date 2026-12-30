#!/bin/bash
set -eu
b=$(realpath "$(dirname "$0")")
t=$(realpath "$b/../../../tasks/$(basename "$(dirname "$b")")")
mkdir -p "$b/$1/logs"
docker run --rm --network none --cpus 2 --memory 4g -v "$t/tests:/tests:ro" -v "$t/environment:/workspace:ro" -v "$b/$1/spatial.py:/workspace/spatial.py:ro" -v "$b/$1/temporal.py:/workspace/temporal.py:ro" -v "$b/$1/logs:/logs" bmebench-base-neuro-signal:arm64 /tests/test.sh
head "$b/$1/logs/verifier/results.json"
