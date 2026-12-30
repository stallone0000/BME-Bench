#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
tag=bmebench-a-$id:dev
suite=$1
shift
for name in "$@"; do
  dir=$a/repair/$suite-$name
  mkdir -p "$dir"
  tests=$t/tests
  solution=$t/solution
  seed=131590
  case $suite in
    original) tests=$a/regression/tests; solution=$a/regression/solution ;;
    stress) seed=853091 ;;
    independent) seed=467280 ;;
    fresh) seed=708342 ;;
    blind) seed=612786 ;;
    pilot) seed=324159 ;;
    dev) ;;
    *) exit 1 ;;
  esac
  docker run --rm --network none --cpus 2 --memory 2800m --memory-swap 2800m -v "$tests:/input:ro" -v "$solution:/solution:ro" -v "$a/a-controls:/controls:ro" -v "$dir:/logs/verifier" "$tag" bash -ec '
    cp -r /input /tests
    sed -i "s/131590+i/$2+i/" /tests/scans.py
    case "$1" in
      oracle*) /solution/solve.sh ;;
      nop) ;;
      strong_competent_baseline|decoupled_or_static|standalone_bypass) cp -r "/controls/$1" /control; sed "s@/solution/@/control/@g" /control/solve.sh | sh ;;
      *) python3 /controls/implement.py "$1" ;;
    esac
    python3 smoke.py
    SECONDS=0
    bash /tests/test.sh
    echo "$1 $SECONDS seconds"
    cat /sys/fs/cgroup/memory.peak /logs/verifier/reward.txt
    head -6 /logs/verifier/results.json
  ' _ "$name" "$seed" | tee "$dir/run.log"
done
