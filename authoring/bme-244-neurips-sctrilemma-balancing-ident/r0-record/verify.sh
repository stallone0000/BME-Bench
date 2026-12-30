#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=bme-244-neurips-sctrilemma-balancing-ident
task=$(realpath "../../tasks/$id")
name=$1
suffix=$2
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --name "sql-244-final-$name-$suffix" -e PYTHONPATH=/workspace -v "$PWD/a-controls:/controls:ro" -v "$task/solution:/oracle:ro" -v "$task/tests:/source:ro" "bmebench-a-$id:dev" bash -ec '
mkdir -p /tests
cp /source/* /tests/
case "$2" in
 unseen*) sed -i s/12784,j,rep/76194923,j,rep/g /tests/grade.py ;;
 blind*) sed -i s/12784,j,rep/45390278,j,rep/g /tests/grade.py ;;
esac
case "$1" in
 oracle) bash /oracle/solve.sh; python3 smoke.py ;;
 nop) bash /controls/nop.sh ;;
 standalone_bypass) cp /controls/standalone_bypass.py /workspace/ ;;
 *) sed -i "/raise NotImplementedError/,$ d" panel/vae.py; cat "/controls/$1.py" >> panel/vae.py ;;
esac
start=$(date +%s)
bash /tests/test.sh
echo wall $(($(date +%s)-start))
echo memory $(cat /sys/fs/cgroup/memory.peak)
' _ "$name" "$suffix"
