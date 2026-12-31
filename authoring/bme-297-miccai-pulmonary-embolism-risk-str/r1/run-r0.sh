#!/bin/bash
set -eu
a="$(dirname "$(realpath "$0")")"
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
mode=$1
seed=${2:-4150021}
count=${3:-448}
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --name "sql-297-$$" -v "$t/tests:/source:ro" -v "$t/solution:/solution:ro" -v "$a/a-controls:/controls:ro" bmebench-a-$id:dev bash -ec '
cp -r /source /tests
sed -i -e "s/^SEED = .*/SEED = $2/" -e "s/^COUNT = .*/COUNT = $3/" /tests/grade.py
case "$1" in
oracle) bash /solution/solve.sh ;;
*) bash "/controls/$1.sh" ;;
esac
bash /tests/test.sh
echo "reward $(cat /logs/verifier/reward.txt)"
cat /sys/fs/cgroup/memory.peak
' -- "$mode" "$seed" "$count"
