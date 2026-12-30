#!/bin/bash
set -eu
id=bme-123-ieeetmc-radarode-an-ode-embedded-d
a="$(dirname "$(realpath "$0")")"
t="$(realpath "$a/../../tasks/$id")"
case "$1" in
    oracle) src="$t/solution" ;;
    *) src="$a/a-controls/$1" ;;
esac
out="$a/round2/$2-$1-$3"
mkdir -p "$out"
mount=()
if [[ $2 != dev ]]; then
    mount=(-v "$a/round2/$2/signals.py:/tests/signals.py:ro")
fi
docker run --rm --network none --cpus 2 --memory=3g --memory-swap=3g -v "$src:/solution:ro" -v "$t/tests:/tests:ro" "${mount[@]}" -v "$out:/logs/verifier" "bmebench-a-$id:dev" bash -ec '
bash /solution/solve.sh
if [[ "$1" == oracle ]]; then python3 smoke.py; fi
TIMEFORMAT="total_verifier_s %3R"
time bash /tests/test.sh
echo reward $(cat /logs/verifier/reward.txt)
echo cgroup_peak_bytes $(cat /sys/fs/cgroup/memory.peak)' verify "$1" > "$out/run.log" 2>&1
tail -3 "$out/run.log"
python3 "$a/summary2.py" "$out/results.json"
