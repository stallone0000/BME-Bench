#!/bin/bash
set -eu
A=$(dirname "$(realpath "$0")")
id=$(basename "$A")
T=$(realpath "$A/../../tasks/$id")
I=bmebench-a-$id:dev
V=$T/tests
if [[ $2 = unseen ]]; then
    V=$A/unseen
fi
if [[ $2 = blind ]]; then V=$A/blind; fi
if [[ $2 = replication ]]; then V=$A/replication; fi
if [[ $2 = holdout ]]; then V=$A/holdout; fi
case "$1" in
    oracle) setup='/solution/solve.sh';;
    nop) setup='python3 smoke.py';;
    standalone_bypass) setup='cp /controls/standalone_bypass.py /workspace/standalone.py';;
    strong_competent_baseline|decoupled_or_static) setup="python3 /solution/install.py /controls/$1.py";;
    *) exit 2;;
esac
docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
    --network none --memory=3g --memory-swap=3g --name "sql-283-$1-$$" \
    -v "$V:/tests:ro" -v "$T/solution:/solution:ro" -v "$A/a-controls:/controls:ro" "$I" \
    bash -ec "$setup; /tests/test.sh; cat /logs/verifier/reward.txt"
