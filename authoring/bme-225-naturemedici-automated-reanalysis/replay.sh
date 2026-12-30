#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=${a##*/}
old=$(realpath "$a/../../easy-pool/${id}__round-0")
j=$(realpath "$a/../../synth/harbor-jobs/bme-sol-bme-225-naturemedici-aut-r0-a1-1798632385/bme-225-naturemedici-automated-r__bpUKVGz")
tag=bmebench-a-$id:r1
name=sql-bme225-r1-replay-$$
temp=$(mktemp -d)
trap 'docker rm -f "$name" >/dev/null 2>&1 || true; rm -rf "$temp"' EXIT
trap 'exit 130' INT TERM HUP
cp "$old"/environment/*.py "$temp/"
(cd "$temp"; python3 "$a/a-controls/r0_winner/recover.py" "$j"
for f in utils.py run_small_filtering.py phase_inference.cpp; do
  cmp "$f" "$a/a-controls/r0_winner/$f"
  sha256sum "$f"
done) >"$a/r1/recovered.sha256"
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    --network none --memory=3g --memory-swap=3g --name "$name" \
    -v "$old/tests:/tests:ro" -v "$old/environment:/archive:ro" -v "$a/a-controls:/controls:ro" -v "$a/../../tasks/$id/solution:/solution:ro" \
    "$tag" bash -euc '
    bash /solution/solve.sh
    python3 -B smoke.py >&2
    rm phase.so
    cp /archive/* /workspace/
    bash /controls/r0_winner/install.sh
    python3 -B smoke.py >&2
    bash /tests/test.sh >&2
    cat /logs/verifier/results.json
    grep -x 1.0 /logs/verifier/reward.txt >&2
' >"$a/r1/replay.json" 2>"$a/r1/replay.log"
