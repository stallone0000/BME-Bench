#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
t=$(dirname "$(dirname "$a")")/tasks/$(basename "$a")
docker run --rm --network none --memory 3g --cpus 2 -v "$t:/pkg:ro" -v "$a:/ref:ro" -e PYTHONPATH=/pkg/environment:/pkg/tests bmebench-a-$(basename "$a"):dev bash -c 'cp -r /pkg/environment/src /workspace/; /ref/a-controls/strong_competent_baseline/apply.sh; export PYTHONPATH=/workspace:/pkg/tests; python3 /ref/probe.py "$@"' _ "$@"
