#!/bin/bash
set -euo pipefail
a="$(cd "$(dirname "$0")" && pwd)"
id="$(basename "$a")"
t="$(dirname "$(dirname "$a")")/tasks/$id"
docker run --rm --network none --cpus=2 --memory=3g \
    -v "$a/pretrain.py:/pretrain.py:ro" -v "$a/pre-blind-tests:/tests:ro" \
    -e PYTHONPATH=/workspace:/tests -w /tmp "bmebench-a-$id:dev" \
    bash -ec 'python3 /pretrain.py; cmp source.json /workspace/source.json && sha256sum source.json'
