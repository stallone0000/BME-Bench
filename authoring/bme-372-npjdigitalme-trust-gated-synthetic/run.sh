#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$PWD")
t=$(realpath "../../tasks/$id")
image=bmebench-a-$id:dev
if [[ $1 == build ]]; then
  docker build -t "$image" "$t/environment"
  exit
fi
name=sql-372-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
for mode in "$@"; do
   extra=()
   case "$mode" in
      stress*) extra=(-v "$PWD/unseen.py:/tests/verify.py:ro");;
   esac
   docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --name "$name" --memory=3g --memory-swap=3g --network none \
    -v "$t/tests:/tests:ro" -v "$t/solution:/solution:ro" -v "$PWD/a-controls:/controls:ro" "${extra[@]}" "$image" bash -ec '
      case "$1" in
      dev*|stress*) /solution/solve.sh; python3 smoke.py;;
      nop|standalone_bypass) bash /controls/"$1".sh;;
      *) sed -i "/^# === submission ===/q" runner.py; cat /controls/"$1".py >> runner.py; python3 smoke.py;;
      esac
      time bash /tests/test.sh
      echo reward=$(cat /logs/verifier/reward.txt)
      echo peak=$(cat /sys/fs/cgroup/memory.peak)
   ' _ "$mode" > "$mode.log" 2>&1 || { tail -c 1500 "$mode.log"; exit 1; }
   echo "$mode"
   tail -5 "$mode.log"
done
