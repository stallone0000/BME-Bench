#!/bin/bash
set -eu
set -o pipefail
id=bme-123-ieeetmc-radarode-an-ode-embedded-d
a="$(dirname "$(realpath "$0")")"
t="$(realpath "$a/../../tasks/$id")"
case "$1" in
    oracle*) src="$t/solution" ;;
    *) src="$a/a-controls/$1" ;;
esac
docker run --network none --rm --cpus 2 --memory=3g --memory-swap=3g -v "$src:/solution:ro" -v "$t/tests:/tests:ro" "bmebench-a-$id:dev" bash -ec '
bash /solution/solve.sh
if [ -e /solution/ODE_solver.inc ]; then python3 smoke.py; fi
TIMEFORMAT="total_verifier_s %3R"
time bash /tests/test.sh
echo reward $(cat /logs/verifier/reward.txt)
echo cgroup_peak_bytes $(cat /sys/fs/cgroup/memory.peak)' 2>&1 | tee "$a/$1.log"
