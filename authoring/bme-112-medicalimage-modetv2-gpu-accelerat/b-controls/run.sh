#!/bin/bash
set -eu
cd "$(dirname "$0")"
task="$(realpath ../../../tasks/$(basename "$(dirname "$PWD")"))"
docker build -q -t b112-verify "$task/environment"
for variant in standalone-bypass naive strong-competent-baseline archived-winner archived-lk repeat; do
    src="$PWD/$variant"
    if [[ $variant == repeat ]]; then src="$task/solution"; fi
    mkdir -p "$variant/logs"
    docker run --rm --network none --cpus 2 --memory 4g --gpus all -v "$task/tests:/tests:ro" -v "$PWD/$variant/logs:/logs/verifier" -v "$src:/submission:ro" b112-verify bash -ec 'cp /submission/*.py /workspace/; python3 -m compileall -q /workspace; /tests/test.sh' > "$variant/output.log" 2>&1
    echo "$variant $(cat "$variant/logs/reward.txt")"
done
