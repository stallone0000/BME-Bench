#!/bin/bash
set -eu
dir="$(dirname "$(realpath "$0")")"
a="$(dirname "$dir")"
id="$(basename "$a")"
t="$(realpath "$a/../../tasks/$id")"
if [[ "$1" == oracle ]]; then
    src="$t/solution"
else
    src="$a/a-controls/$1"
fi
out="$dir/$2-$1"
mkdir -p "$out"
extra=()
if [[ $# -gt 2 ]]; then
    sed "s/^SEED = .*/SEED = $3/" "$t/tests/phantom.py" >"$out/phantom.py"
    extra=(-v "$out/phantom.py:/tests/phantom.py:ro")
fi
docker run --rm --network none --cpus 2 --memory=4g --memory-swap=4g \
    -v "$src:/solution:ro" -v "$t/tests:/tests:ro" "${extra[@]}" -v "$out:/logs/verifier" \
    "bmebench-a-$id:r1" bash -ec '
bash /solution/solve.sh
if [[ "$1" == oracle ]]; then python3 smoke.py; fi
TIMEFORMAT="verifier_s %3R"
time bash /tests/test.sh
echo reward $(cat /logs/verifier/reward.txt)
echo cgroup_peak_bytes $(cat /sys/fs/cgroup/memory.peak)' check "$1" > "$out/run.log" 2>&1
cat "$out/run.log"
python3 "$dir/summary.py" "$out/results.json"
