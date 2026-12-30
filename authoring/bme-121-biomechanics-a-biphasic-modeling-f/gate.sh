#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id_task=${PWD##*/}
T=$(realpath "../../tasks/$id_task")
image=bmebench-a-$id_task:dev
if [ "${1:-}" = build ]; then
  docker build --network=none --pull=false -t "$image" "$T/environment" 2>&1 | tee logs/build.log
  shift
fi
for trial in "$@"; do
  control=${trial%%-*}
  case "$control" in
    oracle*) files=$T/solution;;
    *) files=$PWD/a-controls/$control;;
  esac
  suite=dev
  if [[ "$trial" == *-fresh* ]]; then suite=fresh; fi
  docker run -e SUITE="$suite" --rm --network none --cpus 2 --memory 2800m --memory-swap 2800m \
    -v "$T/tests:/frozen:ro" -v "$files:/solution:ro" "$image" bash -ec '
      cp -r /frozen /tests
      if [ "$SUITE" = fresh ]; then sed -i "s/^SEED = .*/SEED = 93207151/" /tests/bench.py; fi
      /solution/solve.sh
      bash /tests/test.sh
      cat /logs/verifier/results.json; echo
      echo "peak_bytes $(cat /sys/fs/cgroup/memory.peak)"
      echo "reward $(cat /logs/verifier/reward.txt)"' 2>&1 | tee "logs/$trial.log"
done
