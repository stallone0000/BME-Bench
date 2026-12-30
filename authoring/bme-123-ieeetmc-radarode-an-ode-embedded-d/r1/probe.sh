#!/bin/bash
set -eu
dir="$(dirname "$(realpath "$0")")"
a="$(dirname "$dir")"
id="$(basename "$a")"
t="$(realpath "$a/../../tasks/$id")"
docker run --rm --network none --cpus 2 --memory 4g -v "$t/tests:/tests:ro" -v "$dir/causal_probe.py:/probe.py:ro" -v "$dir/check_inputs.py:/input.py:ro" "bmebench-a-$id:r1" bash -ec 'PYTHONPATH=/tests python3 /probe.py; PYTHONPATH=/tests python3 /input.py'
