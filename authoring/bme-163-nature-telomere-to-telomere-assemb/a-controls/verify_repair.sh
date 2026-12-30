#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$(dirname "$here")")
task="$here/../../../tasks/$id"
label=${1:?run label}
mode=${2:-oracle}
suite=${3:-blind}
out="$here/repair-results/$label"
mkdir -p "$out"
test ! -e "$out/results.json"
cache_args=()
if [[ -n "${CACHE_DIR:-}" ]]; then
    mkdir -p "$CACHE_DIR"
    cache_args=(-v "$CACHE_DIR:/cache")
fi
docker run --rm "${cache_args[@]}" --network none --gpus all --cpus=2 --memory=3g --memory-swap=3g \
    -v "$task/solution:/solution:ro" -v "$task/tests:/tests:ro" \
    -v "$here:/controls:ro" -v "$out:/logs/verifier" \
    "bmebench-a-$id:dev" bash -euc '
    if [[ $1 == oracle ]]; then /solution/solve.sh; else bash "/controls/ctrl_$1.sh"; fi
    start=$SECONDS
    case "$2" in
      blind) bash /tests/test.sh ;;
      unseen) python3 /controls/unseen.py ;;
      dev|fresh|holdout)
        args=(--seed-base 163000)
        if [[ $2 == fresh ]]; then args=(--seed-base 463000 --stress-shift); fi
        if [[ $2 == holdout ]]; then args=(--seed-base 563000 --stress-shift); fi
        if [[ -d /cache ]]; then args+=(--cache-dir /cache); fi
        python3 /controls/eval_suite.py "${args[@]}" --label "$2" --out-json /logs/verifier/results.json ;;
      regress) python3 /controls/regression_repair.py ;;
      smoke) python3 /workspace/smoke/check_smoke.py ;;
      *) exit 2 ;;
    esac
    echo "$((SECONDS-start))" > /logs/verifier/seconds
    cat /sys/fs/cgroup/memory.peak > /logs/verifier/memory.peak
    ' verify "$mode" "$suite" > "$out/run.log" 2>&1
tail -5 "$out/run.log"
