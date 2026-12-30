#!/bin/bash
set -eu
cd "$T"
docker run --rm --memory=3g --cpus=2 --network none -v "$T/tests:/tests:ro" -v "$A/profile_run.py:/profile.py:ro" -v "${2:-$T/solution}:/solution:ro" "$I" sh -c "/solution/solve.sh && python3 /profile.py $1; cat /sys/fs/cgroup/memory.peak"
