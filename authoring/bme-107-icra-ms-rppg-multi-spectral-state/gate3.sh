#!/bin/bash
set -eu -o pipefail
a=$(cd "$(dirname "$0")"; pwd)
id=${a##*/}
t=$(realpath "$a/../../tasks/$id")
for name in "$@"; do
    src=$a/a-controls/$name
    install=/candidate/install.sh
    if [[ $name == oracle* ]]; then
        src=$t/solution
        install=/candidate/solve.sh
    fi
    override=()
    if [[ $name == oracle_frozen ]]; then
        override=(-v "$a/repair3/frozen-verify.py:/root/hidden/verify.py:ro")
    fi
    mkdir -p "$a/repair3/$name"
    echo "===== $name"
    docker run --rm --network none --cpus 2 --memory 3g --memory-swap 3g \
      -v "$t/tests:/root/hidden:ro" "${override[@]}" -v "$src:/candidate:ro" -v "$a/repair3/$name:/logs/verifier" \
      "bmebench-a-$id:dev" bash -ec '
        cp -r /root/hidden /tests
        bash "$1"
        start=$(date +%s%N)
        timeout 600 bash /tests/test.sh
        end=$(date +%s%N)
        echo "elapsed_ns $((end-start))"
        echo "reward $(cat /logs/verifier/reward.txt)"
        echo "peak_bytes $(cat /sys/fs/cgroup/memory.peak)"
      ' _ "$install" 2>&1 | tee "$a/repair3/$name/output.log"
done
