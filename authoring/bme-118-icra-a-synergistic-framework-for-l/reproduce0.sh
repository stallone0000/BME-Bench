#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/easy-pool/${id}__round-0
tag=bmebench-a-$id:r1
trap 'docker rmi -f "$tag" || true' EXIT
docker build --network none -t "$tag" "$t/environment"
tar -c --owner=0 --group=0 --numeric-owner --mtime='@0' -C "$t" tests -C "$a/a-controls/r0_winner" --transform='s,^\.,solution,' . |
docker run --rm -i --cpus=2 --memory=3g --memory-swap=3g --network none "$tag" bash -ec '
    tar -xf - -C /
    chmod 700 /tests /solution
    bash /solution/solve.sh
    bash /tests/test.sh >&2
    test "$(cat /logs/verifier/reward.txt)" = 1.0
    cat /logs/verifier/results.json
  ' | cmp - "$a/r1/r0-reference.json"
echo 'All Round 0 result bytes match the archived winner.'
