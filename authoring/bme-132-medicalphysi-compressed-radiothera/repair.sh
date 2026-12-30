#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$PWD
id=${a##*/}
t=${a%/authoring/*}/tasks/$id
for name; do
  src=$t/solution
  cases=$t/tests/courses.py
  case $name in
    blind*) cases=$a/r2/blind.py ;;
    pilot*) cases=$a/r2/pilot.py ;;
    fresh*) cases=$a/r2/fresh.py ;;
    frozenStrong) cases=$a/r2/frozen.py; src=$a/a-controls/strong_competent_baseline ;;
    frozen*) cases=$a/r2/frozen.py ;;
    dev*) ;;
    *) src=$a/a-controls/$name ;;
  esac
  start=$(date +%s%N)
  docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g \
    -v "$src:/solution:ro" -v "$t/tests:/hidden:ro" -v "$cases:/cases:ro" \
    bmebench-a-$id:dev bash -ec '
      cp -R /hidden /tests; cp /cases /tests/courses.py
      python3 smoke.py >&2
      bash /solution/solve.sh
      python3 smoke.py >&2
      bash /tests/test.sh >&2
      cat /logs/verifier/results.json
      echo reward $(cat /logs/verifier/reward.txt) >&2
      cat /sys/fs/cgroup/memory.peak >&2 || true' >r2/$name.json 2>r2/$name.log
  echo elapsed_ms $((($(date +%s%N)-start)/1000000)) >>r2/$name.log
  echo "$name"; tail -4 r2/$name.log
done
