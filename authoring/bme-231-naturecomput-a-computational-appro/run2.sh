#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=${a##*/}
t="$(dirname "$(dirname "$a")")/tasks/$id"
img=bmebench-a-$id:r2
name=sql-231-r2-$$
cleanup() { docker rm -f "$name" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
for who in "$@"; do
  control=$a/a-controls/$who
  seed=
  case $who in
    pilot*|dev*|repeat*) control=$t/solution;;
    fresh*) control=$t/solution; seed=${who#fresh};;
  esac
  tar -C "$t" --owner=0 --group=0 -cf - tests environment | docker run -i --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=4096m --name "$name" \
    -v "$control:/control:ro" -v "$a/pilot2.py:/pilot.py:ro" "$img" bash -ec '
      tar -C / -xf -
      chmod 700 /tests
      if [[ "$2" == pilot* ]]; then cp /environment/* /workspace/; fi
      /control/solve.sh
      if [[ "$2" != nop ]]; then python3 smoke.py; fi
      if [[ "$2" == pilot* ]]; then PYTHONPATH=/workspace:/tests python3 -u /pilot.py "${2#pilot}"; exit; fi
      if [[ -n "$1" ]]; then
        sed -i "s/^SEED_MAIN = .*/SEED_MAIN = $1/; s/^SEED_EDGE = .*/SEED_EDGE = $((1+$1))/; s/^SEED_SHIFT = .*/SEED_SHIFT = $((2+$1))/" /tests/verify_blind.py
      fi
      time /tests/test.sh
      printf "reward=\n"; cat /logs/verifier/reward.txt
      cat /sys/fs/cgroup/memory.peak
      cat /logs/verifier/results.json
    ' bash "$seed" "$who" 2>&1 | tee "$a/r2-logs/$who.log"
done
