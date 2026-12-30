#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
docker run --rm --gpus all --network none --cpus 2 --memory 3g --memory-swap 3g \
  -v "$t/solution:/solution:ro" -v "$t/tests:/suite:ro" "bmebench-a-$id:r2" bash -c '
    set -eu
    cd /workspace
    make smoke
    /solution/solve.sh
    make smoke
    for seed in 705832 583761944 420096137; do
      sed "s/BASE_SEED = 705832/BASE_SEED = $seed/" /suite/gen_workloads.py >/tmp/gen.py
      python3 /tmp/gen.py /tmp/data
      for run in 1 2; do
        ./engine /tmp/data/suite12.in /tmp/raw.bin
        digest=$(sha256sum /tmp/raw.bin)
        echo "$seed $run $digest"
        if [ "$run" = 1 ]; then first=$digest; else test "$digest" = "$first"; fi
      done
    done
    echo "All three pairs matched"
  ' 2>&1 | tee "$a/r2-verify/repeat.log"
