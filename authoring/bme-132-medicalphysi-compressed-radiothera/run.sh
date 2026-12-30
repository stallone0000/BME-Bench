#!/bin/bash
set -euo pipefail
A="$(cd "$(dirname "$0")" && pwd)"
id=bme-132-medicalphysi-compressed-radiothera
T="$(dirname "$(dirname "$A")")/tasks/$id"
D="bmebench-a-${id}:r1"
cd "$A"
mkdir -p r1-evidence
for name; do
    source="$A/a-controls/$name"
    generator="$T/tests/fields.py"
    case "$name" in
        fresh*) source="$T/solution"; generator="$A/r1-evidence/fresh.py" ;;
        dev*) source="$T/solution" ;;
    esac
    if [[ "$name" = holdout* ]]; then source="$T/solution"; generator="$A/r1-evidence/preliminary/fresh.py"; fi
    prefix="r1-evidence/$name"
    begin=$(date +%s%N)
    docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g \
        -v "$source:/solution:ro" -v "$T/tests:/hidden:ro" -v "$generator:/generator:ro" \
        "$D" bash -ec 'cp -R /hidden /tests; cp /generator /tests/fields.py
        python3 smoke.py >&2
        bash /solution/solve.sh; python3 smoke.py >&2; bash /tests/test.sh >&2
        cat /logs/verifier/results.json
        echo reward $(cat /logs/verifier/reward.txt) >&2
        echo peak_bytes $(cat /sys/fs/cgroup/memory.peak) >&2' >"$prefix.json" 2>"$prefix.log"
    echo elapsed_ms $((($(date +%s%N)-begin)/1000000)) >> "$prefix.log"
    echo "$name"; tail -3 "$prefix.log"
done
