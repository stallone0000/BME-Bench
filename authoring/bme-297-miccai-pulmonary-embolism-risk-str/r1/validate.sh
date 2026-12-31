#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
a=$(dirname "$PWD")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
mode=$1
seed=${2:-release}
dest=logs/${3:-${mode}_${seed}}
if [[ $seed = archive ]]; then t=$(realpath "$a/../../easy-pool/${id}__round-0"); fi
mkdir -p "$dest"
name=sql-297-r1-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
trap 'exit 1' INT TERM HUP
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=4g --name "$name" -v "$t/environment:/starter:ro" -v "$t/tests:/source:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" -v "$PWD/$dest:/logs/verifier" bmebench-a-$id:r1 bash -ec '
cp -r /source /tests
if [[ "$2" = archive ]]; then cp /starter/*.py /workspace/; fi
if [[ "$2" =~ ^[0-9]+$ ]]; then sed -i "s/^BASE_SEED = .*/BASE_SEED = $2/" /tests/generator.py; fi
sed -i "s/^CASES_PER_REGIME = .*/CASES_PER_REGIME = 2688/" /tests/generator.py
case "$1" in
oracle) bash /solution/solve.sh ;;
*) bash "/controls/$1.sh" ;;
esac
sha256sum *.py
python3 smoke.py
bash /tests/test.sh
echo "reward $(cat /logs/verifier/reward.txt)"
cat /sys/fs/cgroup/memory.peak
' -- "$mode" "$seed" 2>&1 | tee "$dest/run.log"
