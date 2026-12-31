#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$PWD
id=$(basename "$a")
t=$(realpath "../../tasks/$id")
name=sql-bme262-a-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM HUP
for c in "$@"; do
    out="$a/checks/r1/$c"
    mkdir -p "$out"
    tests="$t/tests"
    bind=()
    case "$c" in
        replay) tests="$a/../../easy-pool/${id}__round-0/tests"; action='sh /controls/r0_winner.sh';;
        oracle*|fresh*) action='sh /solution/solve.sh && python3 smoke.py'
            if [[ $c == fresh* ]]; then
                sed 's/^SUITE = 680241$/SUITE = 45199712/' "$tests/verify.py" > "$out/validation.py"
                grep -q '^SUITE = 45199712$' "$out/validation.py"
                bind=(-v "$out/validation.py:/tests/verify.py:ro")
            fi;;
        *) action="sh /controls/$c.sh";;
    esac
    echo "$c"
    docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --memory=3g --network=none --name "$name" -v "$tests:/tests:ro" "${bind[@]}" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" -v "$out:/logs/verifier" "bmebench-a-$id:r1" bash -ec "$action && bash /tests/test.sh && cat /logs/verifier/reward.txt && cat /sys/fs/cgroup/memory.peak" | tee "$out/run.log"
done
