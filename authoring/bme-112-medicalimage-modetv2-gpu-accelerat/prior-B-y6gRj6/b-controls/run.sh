#!/bin/bash
set -eu
base=$(cd "$(dirname "$0")" && pwd)
task=$(cd "$base/../../../tasks/$(basename "$(dirname "$base")")" && pwd)
docker build --network none -t b112-verify "$task/environment"
for name in "$@"; do
  folder=$base/$name
  mkdir -p "$folder/log"
  docker run --network none --rm --gpus all --cpus 2 --memory 4g \
    -v "$task/tests:/tests:ro" -v "$folder:/control:ro" -v "$folder/log:/logs/verifier" \
    b112-verify bash -ec 'for f in /control/*.py; do if test -f "$f"; then cp "$f" /workspace/; fi; done
    /tests/test.sh; cat /logs/verifier/reward.txt'
done
