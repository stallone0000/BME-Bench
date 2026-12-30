#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=${PWD##*/}
t=$(realpath "../../tasks/$id")
for tag in "${@}"; do
    if [[ "$tag" == oracle* ]]; then
        src="$t/solution"
        entry=solve.sh
    else
        src="$PWD/a-controls/$tag"
        entry=run.sh
    fi
    docker run --rm --memory=3g --memory-swap=3g --cpus=2 --network none \
       -v "$src:/control:ro" -v "$t/tests:/suite:ro" "bmebench-a-$id:dev" \
       bash -euc 'cp -r /suite /tests; bash "/control/$1"
       start=$(date +%s%N)
       /tests/test.sh
       cat /logs/verifier/results.json; echo
       echo "verify_ns $(($(date +%s%N)-start))"
       echo "memory_peak $(cat /sys/fs/cgroup/memory.peak)"
       echo "reward $(cat /logs/verifier/reward.txt)"' gate "$entry" 2>&1 | tee "runs/$tag.log"
done
