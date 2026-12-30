#!/bin/bash
set -eu
A=$(dirname "$(realpath "$0")")
id=${A##*/}
T=$A/../../tasks/$id
docker run --rm --network none --cpus 2 --memory=3g -v "$A/probe.py:/probe.py:ro" -v "$T/tests:/tests:ro" -e PYTHONPATH=/workspace:/tests -v "$1/networks.py:/workspace/model/networks.py:ro" -v "$1/mesh_operations.py:/workspace/model/mesh_operations.py:ro" "bmebench-a-$id:dev" python3 /probe.py
