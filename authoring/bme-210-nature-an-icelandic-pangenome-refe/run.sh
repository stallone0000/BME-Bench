#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
id=${a##*/}
t="$a/../../tasks/$id"
tag=bmebench-a-$id:dev
for run in "$@"; do
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
      --network none --memory 3g -v "$a:/private:ro" -v "$t/tests:/suite:ro" -v "$t/solution:/solution:ro" "$tag" bash -ec '
        cp -r /suite /tests
        case "$1" in
          fresh*) sed -i "s/^SEED=.*/SEED=652981417/" /tests/verify.py; /solution/solve.sh ;;
          dev*) /solution/solve.sh ;;
          *) /private/a-controls/"$1" ;;
        esac
        time /tests/test.sh
        echo reward $(cat /logs/verifier/reward.txt)
        echo peak $(cat /sys/fs/cgroup/memory.peak)
      ' bash "$run" > "$a/verified/$run.log" 2>&1
    cat "$a/verified/$run.log"
done
