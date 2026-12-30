#!/bin/bash
set -eu
cd "$(dirname "$0")"
tag="bmebench-a-$(basename "$PWD"):dev"
t="$PWD/../../tasks/$(basename "$PWD")"
if [[ "$1" == build ]]; then docker build --network none -t "$tag" "$t/environment"; exit; fi
step="/solution/solve.sh"
if [[ "$1" != oracle ]]; then step="bash /controls/$1/run.sh"; fi
tests="$t/tests"
if [[ "${2:-}" == fresh ]]; then tests="$PWD/fresh"; fi
docker run --rm --network none --cpus 2 --memory=3g --memory-swap=3g -v "$tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$PWD/a-controls:/controls:ro" "$tag" bash -ec "$step; bash /tests/test.sh; cat /sys/fs/cgroup/memory.peak"
