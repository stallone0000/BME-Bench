#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=${a##*/}
t="$(dirname "$(dirname "$a")")/easy-pool/${id}__round-0"
img=bmebench-a-$id:r1
mkdir -p "$a/r1-logs"
name=sql-231-r1-$$
cleanup() { docker rm -f "$name" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
for who in r0_winner; do
  control=$a/a-controls/$who
  seed=
  case $who in
   pilot*|dev*|repeat*) control=$t/solution;;
   fresh*) control=$t/solution; seed=${who#fresh};;
  esac
  tar -C "$t" --owner=0 --group=0 -cf - tests environment | docker run -i --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3500m --name "$name" \
    -v "$control:/control:ro" -v "$a/pilot1.py:/pilot.py:ro" "$img" bash -ec '
      tar -C / -xf -
      cp /environment/* /workspace/
      /control/solve.sh
      if [[ "$2" != nop ]]; then python3 smoke.py; fi
      if [[ "$2" == pilot* ]]; then PYTHONPATH=/workspace:/tests python3 -u /pilot.py "${2#pilot}"; exit; fi
      if [[ -n "$1" ]]; then sed -i "s/^SEED = .*/SEED = $1/" /tests/verify_blind.py; fi
      time /tests/test.sh
      printf "reward="; cat /logs/verifier/reward.txt
      cat /sys/fs/cgroup/memory.peak
      cat /logs/verifier/results.json
    ' bash "$seed" "$who" 2>&1 | tee "$a/r1-logs/archived.log"
done
