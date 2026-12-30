#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
variant=$1
seed=${2:-734593}
name=sql-237-r2-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' TERM INT HUP
if [[ "$variant" == archive ]]; then t=$(dirname "$(dirname "$a")")/easy-pool/${id}__round-1; fi
tar -C "$t" -cf - tests solution -C "$(realpath "$a")" a-controls | docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --name "$name" --network none --memory=3g --memory-swap=3g \
    -i "bmebench-a-$id:r2" bash -ec '
    tar -C / -xf -
    mv /a-controls /controls
    chmod 700 /controls /solution /tests
    case "$1" in
      archive) bash /controls/r1_winner/install.sh;;
      smoke) python3 smoke.py; bash /solution/solve.sh; python3 smoke.py; exit;;
      dev*|work*|fresh*|pilot*|audit) bash /solution/solve.sh;;
      *) bash /controls/"$1"/install.sh;;
    esac
    if [[ "$1" == audit ]]; then python3 -I -B /controls/audit.py "$2"; exit; fi
    start=$(date +%s%N)
    sed -i "s/^SEED = .*/SEED = $2/" /tests/generator.py
    bash /tests/test.sh
    echo elapsed_ms $(( ($(date +%s%N)-start)/1000000 ))
    echo bytes_peak $(cat /sys/fs/cgroup/memory.peak)
    cat /logs/verifier/results.json
    echo reward $(cat /logs/verifier/reward.txt)
    ' bash "$variant" "$seed" 2>&1 | tee "$a/logs-r2/$variant.log"
