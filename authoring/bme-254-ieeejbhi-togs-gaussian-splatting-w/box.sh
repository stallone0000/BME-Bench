#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
img=bmebench-a-$id:dev
whichrun=$1
suite=$2
code=$a/a-controls/$whichrun/run.sh
if [[ $whichrun = oracle ]]; then code=$t/solution/solve.sh; fi
docker run --name "sql-254-${whichrun}-${suite}-$$" --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 --network none --memory=3g --memory-swap=3g -v "$code:/script:ro" -v "$t/tests:/original:ro" -e SUITE="$suite" "$img" bash -ec '
cp -r /original /tests
if [[ $SUITE = fresh ]]; then sed -i "s/^SEED = .*/SEED = 603701882/" /tests/verify.py; fi
if [[ $SUITE = blind ]]; then sed -i "s/^SEED = .*/SEED = 230117041/" /tests/verify.py; fi
if [[ $SUITE = holdout ]]; then sed -i "s/^SEED = .*/SEED = 946512003/" /tests/verify.py; fi
bash /script
bash /tests/test.sh
echo reward $(cat /logs/verifier/reward.txt)
echo peak $(cat /sys/fs/cgroup/memory.peak)
'
