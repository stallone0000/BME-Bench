#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$PWD")
task=$(realpath "../../tasks/$id")
image=bmebench-a-$id:dev
out=$PWD/evidence/r2/release
mkdir -p "$out"
(cd ../..; sha256sum -c "authoring/$id/evidence/r2/current.sha256")
docker build -q -t "$image" "$task/environment" >"$out/image.txt"
if (( $# == 0 )); then
    set -- nop standalone_bypass decoupled_or_static strong_competent_baseline dev1 dev2 fresh1 fresh2
fi
for run in "$@"; do
    setup=/solution/solve.sh
    bind=$task/solution:/solution:ro
    case $run in
        dev*|fresh*) ;;
        *) setup=/controls/$run.sh; bind=$PWD/a-controls:/controls:ro ;;
    esac
    mkdir -p "$out/$run"
    docker run --rm --cpuset-cpus=5-9,15-19 --network none --cpus=2 --memory=3g --memory-swap=3g \
      -v "$task/tests:/source:ro" -v "$bind" -v "$out/$run:/logs/verifier" "$image" bash -ec '
        cp -r /source /tests
        if [[ $2 == fresh* ]]; then
            sed -i s/68741/1493251/ /tests/phantom.py
            sed -i s/12500/49328/ /tests/metrics.py
        fi
        bash "$1"
        time bash /tests/test.sh
        echo reward "$(cat /logs/verifier/reward.txt)"
        echo peak_bytes "$(cat /sys/fs/cgroup/memory.peak)"
        chmod 755 /logs/verifier
      ' _ "$setup" "$run" >"$out/$run.log" 2>&1
    tail -5 "$out/$run.log"
done
