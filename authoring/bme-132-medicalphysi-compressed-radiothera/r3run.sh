#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$PWD
id=${a##*/}
t=${a%/authoring/*}/tasks/$id
for name; do
  src=$t/solution
  cases=$t/tests/courses.py
  score=$t/tests/score.py
  case $name in
    fresh*) cases=$a/r3/fresh.py ;;
    blind*) cases=$a/r3/blind.py ;;
    holdout*) cases=$a/r3/holdout.py ;;
    stress*) cases=$a/r3/stress.py ;;
    original*) score=$a/r3/original_score.py ;;
    pilot*) cases=$a/r3/pilot.py ;;
    dev*|probe*) ;;
    *) src=$a/a-controls/$name ;;
  esac
  start=$(date +%s%N)
  docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g \
    -v "$src:/solution:ro" -v "$t/tests:/hidden:ro" -v "$cases:/cases:ro" -v "$score:/score:ro" \
    bmebench-a-$id:dev bash -ec '
      cp -R /hidden /tests; cp /cases /tests/courses.py; cp /score /tests/score.py
      python3 smoke.py >&2
      bash /solution/solve.sh
      python3 smoke.py >&2
      bash /tests/test.sh >&2
      cat /logs/verifier/results.json
      echo reward $(cat /logs/verifier/reward.txt) >&2
      cat /sys/fs/cgroup/memory.peak >&2 || true' >r3/$name.json 2>r3/$name.log
  echo elapsed_ms $((($(date +%s%N)-start)/1000000)) >>r3/$name.log
  echo "$name"; tail -4 r3/$name.log
done
