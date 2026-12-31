#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=${PWD##*/}
task=$(realpath "../../tasks/$id")
mode=$1
label=${2:-$mode}
seed=${3:-}
out="$PWD/r1-results/$label"
mkdir -p "$out"
tmp=$(mktemp -d)
name="sql-255-r1-$$"
cleanup() {
    docker rm -f "$name" >/dev/null 2>&1 || true
    rm -rf "$tmp"
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
cp -r "${TEST_ROOT:-$task/tests}" "$tmp/tests"
if [[ -n $seed ]]; then
    sed -i "s/^MASTER_SEED = .*/MASTER_SEED = $seed/" "$tmp/tests/suite_gen.py"
fi
if [[ -n ${SIZE:-} ]]; then
    sed -i "s/^CLIPS_PER_REGIME = .*/CLIPS_PER_REGIME = $SIZE/" "$tmp/tests/suite_gen.py"
fi
grep -E '^MASTER_SEED|^CLIPS_PER_REGIME' "$tmp/tests/suite_gen.py" > "$out/manifest"
(cd "$tmp"; sha256sum tests/*) >> "$out/manifest"
if [[ $mode == oracle ]]; then
    cp -r "$task/solution" "$tmp/submission"
else
    cp -r "a-controls/$mode" "$tmp/submission"
fi
(cd "$tmp"; sha256sum submission/*) >> "$out/manifest"
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    --name "$name" --memory=4g --network none -v "$tmp/tests:/tests:ro" -v "$tmp/submission:/solution:ro" \
    -v "$out:/logs/verifier" "bmebench-a-$id:r1" bash -ec '
    bash /solution/solve.sh
    python3 smoke.py
    /tests/test.sh
    cat /logs/verifier/reward.txt
    cat /sys/fs/cgroup/memory.peak
    ' | tee "$out/log"
