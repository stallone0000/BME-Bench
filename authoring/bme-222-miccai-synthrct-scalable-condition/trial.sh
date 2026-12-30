#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
task=$(basename "$PWD")
t=$(realpath "../../tasks/$task")
tag="bmebench-a-$task:dev"
if [ "$1" = build ]; then
    docker build -t "$tag" "$t/environment"
    exit
fi
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
 --memory=3g --memory-swap=3g --network none -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" \
 -v "$PWD/a-controls:/controls:ro" "$tag" bash -ec '
 case "$1" in
    reference) /solution/solve.sh ;;
    nop) /controls/nop.sh ;;
    standalone_bypass) cp /controls/standalone_bypass.py . ;;
    *) mkdir -p /tmp/patch; cp /solution/solve.sh /tmp/patch/
       cp "/controls/$1.py" /tmp/patch/methods.py
       /tmp/patch/solve.sh ;;
 esac
 if [ "$2" = smoke ]; then python3 smoke.py; exit; fi
 if [ "$2" = dev ]; then
     /tests/test.sh
 else
     mkdir -p /logs/verifier
     echo 0.0 > /logs/verifier/reward.txt
     if python3 -I -B -c "import sys;sys.path.insert(0,\"/tests\");import check; sys.exit(0 if check.evaluate($2) else 1)"; then
         echo 1.0 > /logs/verifier/reward.txt
     fi
 fi
 echo reward $(cat /logs/verifier/reward.txt)
 echo peak $(cat /sys/fs/cgroup/memory.peak)
' bash "$1" "${2:-dev}"
