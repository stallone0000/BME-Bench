#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
id=$(basename "$PWD")
t=$(realpath "../../tasks/$id")
docker run --rm -i --cpus 2 --memory 3g --memory-swap 3g --network none -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" "bmebench-a-$id:dev" bash -e <<'INNER'
bash /solution/solve.sh
cp recovery.py /tmp/original
for fault in edge nonfinite size protected; do
  echo "$fault"
  cp /tmp/original recovery.py
  case "$fault" in
    edge) sed -i '/^    return flow,/i\    flow[0] = 5.1' recovery.py ;;
    nonfinite) sed -i '/^    return flow,/i\    flow[-1] = np.nan' recovery.py ;;
    size) sed -i 's/return flow,signal/return flow[:-1],signal/' recovery.py ;;
    protected) echo '# edited' >> residual.py ;;
  esac
  bash /tests/test.sh
  test "$(cat /logs/verifier/reward.txt)" = "0.0"
done
INNER
