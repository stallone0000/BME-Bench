#!/bin/bash
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$A")
T=$(cd "$A/../../tasks/$id" && pwd)
mkdir -p "$A/results"
for trial in "$@"; do
  mode=${trial%%-*}
  extra=()
  if [[ "$mode" == stress || "$mode" == fresh ]]; then
    seed=$(cat "$A/$mode-seed")
    sed "s/^SEED=.*/SEED=$seed/" "$T/tests/grade.py" > "$A/results/$trial.py"
    extra=(-v "$A/results/$trial.py:/tests/grade.py:ro")
  fi
  docker run --rm --network none --memory=3g --cpus=2 -v "$T/tests:/tests:ro" -v "$T/solution:/solution:ro" -v "$A/a-controls:/controls:ro" "${extra[@]}" -e MODE="$mode" "bmebench-a-$id:dev" /bin/bash -ec '
    case "$MODE" in
       dev|stress|fresh) /solution/solve.sh ;;
       nop) /controls/nop.sh ;;
       standalone_bypass) cp /controls/standalone_bypass.py evaluateModel.py ;;
       *) cp /controls/runSim.hpp . ; cp "/controls/$MODE.py" evaluateModel.py ;;
    esac
    /tests/test.sh
    echo reward "$(cat /logs/verifier/reward.txt)"
    echo peak "$(cat /sys/fs/cgroup/memory.peak)"
  ' 2>&1 | tee "$A/results/$trial.log"
done
