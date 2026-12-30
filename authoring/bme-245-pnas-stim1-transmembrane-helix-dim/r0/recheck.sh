#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
idtask="${PWD##*/}"
tag="bmebench-a-$idtask:dev"
task="$(realpath ../../tasks/"$idtask")"
docker build -q -t "$tag" "$task/environment"
trap 'docker rmi -f "$tag" || true' EXIT
run_campaign() {
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
        --memory=3g --memory-swap=3g --network none --name "sql-245-recheck-$$" \
        -v "$task/tests:/tests:ro" -v "$task/solution:/solution:ro" -v "$PWD/a-controls:/controls:ro" "$tag" bash -ec "$1"
}
for x in nop standalone_bypass decoupled_or_static strong_competent_baseline; do
    run_campaign "/controls/$x.sh; /tests/test.sh; cat /sys/fs/cgroup/memory.peak" |tee "results/$x.log"
done
run_campaign '/solution/solve.sh; python3 /controls/audit.py' |tee results/audit.log
run_campaign '/solution/solve.sh; sed -i "s/for _ in range(2):/for _ in range(0):/" core/rcmodel.py; /tests/test.sh' |tee results/kinetics_only.log
for suite in dev unseen blind; do
    case $suite in
        dev) seed=792371 ;;
        unseen) seed=33169103 ;;
        blind) seed=839781503 ;;
    esac
    cmd="cd /tests; python3 -I -B -c 'import sys; sys.path.insert(0,\"/tests\"); import check; print(float(check.main($seed)))'"
    if [[ $suite == dev ]]; then cmd=/tests/test.sh; fi
    for rep in 1 2; do
        run_campaign "/solution/solve.sh; python3 smoke.py; $cmd; cat /sys/fs/cgroup/memory.peak" |tee "results/$suite$rep.log"
    done
done
