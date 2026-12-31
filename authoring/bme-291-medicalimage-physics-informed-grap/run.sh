#!/bin/bash
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$A")
T=$(realpath "$A/../../tasks/$id")
img=bmebench-a-$id:r2
src=$T/solution
entry=solve.sh
if [ "$1" != oracle ]; then src=$A/a-controls/$1; entry=install.sh; fi
dest=$A/runs-r2/$2
mkdir -p "$dest"
suite=$T/tests
if [ "${3:-}" = old ]; then suite=$A/round1/tests; fi
name="sql-291-r2-$2-$$"
private=$(mktemp -d "$A/runs-r2/.suite.XXXXXX")
trap 'docker rm -f "$name" >/dev/null 2>&1 || true; rm -rf "$private"' EXIT
trap 'exit 130' INT TERM HUP
cp -r "$suite" "$private/tests"
cp -r "$src" "$private/src"
if [ "${3:-}" != "" ] && [ "$3" != old ]; then
    sed -i "s/^SEED = .*/SEED = $3/" "$private/tests/run_verifier.py"
fi
( cd "$private"; find tests src -type f -print0 | sort -z | xargs -0 sha256sum ) > "$dest/inputs.sha256"
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
 --network=none --memory=4g --memory-swap=4g --name "$name" \
 -v "$private:/private:ro" -v "$dest:/logs/verifier" "$img" \
 bash -ec "cp -r /private/tests /tests; cp -r /private/src /solution; chmod 700 /solution; bash /solution/$entry; start=\$(date +%s%N); bash /tests/test.sh; echo \$((\$(date +%s%N)-start)) >/logs/verifier/ns; cat /sys/fs/cgroup/memory.peak > /logs/verifier/peak; cat /logs/verifier/reward.txt" 2>&1 | tee "$dest/output.log"
