#!/bin/bash
set -eu
cd "$(dirname "$0")"
task=$(realpath ../../../../tasks/bme-101-cvpr-phase-net-physics-grounded-ha)
for name in "$@"; do
 mkdir -p "$name/logs" "$name/tests"
 cp "$task"/tests/* "$name/tests/"
 cp "$task"/environment/*.py "$name/"
 if test "$name" != nop; then cp ../"$name"/{spatial,temporal}.py "$name/"; fi
 docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g -v "$PWD/$name:/source:ro" -v "$PWD/$name/logs:/logs" bmebench-base-neuro-signal:arm64 bash -c 'mkdir -p /workspace; cp /source/*.py /workspace; cp -r /source/tests /tests; /tests/test.sh; chmod 755 /logs/verifier' > "$name/stdout"
 cat "$name/logs/verifier/reward.txt"
done
