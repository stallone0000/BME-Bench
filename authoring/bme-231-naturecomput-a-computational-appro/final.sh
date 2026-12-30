#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=${a##*/}
t="$(dirname "$(dirname "$a")")/tasks/$id"
img=bmebench-a-$id:dev
mkdir -p "$a/final-logs"
for who in "$@"; do
  control=$a/a-controls/$who
  seed=116271
  case $who in
   dev*) control=$t/solution;;
   fresh*) control=$t/solution; seed=49621873;;
   holdout*) control=$t/solution; seed=7239982;;
   stressA*) control=$t/solution; seed=825994;;
   stressB*) control=$t/solution; seed=390866;;
  esac
  tar -C "$t" --owner=0 --group=0 -cf - tests | docker run -i --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=2850m --name "sql-231-$who" \
    -v "$control:/control:ro" "$img" bash -ec '
      tar -C / -xf -
      sed -i "s/^SEED = .*/SEED = $1/" /tests/grade.py
      /control/solve.sh
      if [[ "$2" != "nop" && "$2" != "standalone_bypass" ]]; then python3 smoke.py; fi
      /tests/test.sh || echo "worker rejected"
      printf "reward="; cat /logs/verifier/reward.txt
      if test -f /sys/fs/cgroup/memory.peak; then cat /sys/fs/cgroup/memory.peak; fi
    ' bash "$seed" "$who" 2>&1 | tee "$a/final-logs/$who.log"
done
