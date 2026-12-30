#!/bin/bash
# Private diagnostic. Suppress matcher output and disable its dependency assertion.
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$PWD")
t=$PWD/../../tasks/$id
docker run --rm --network none --cpus 2 --memory=3g --memory-swap=3g --gpus all -v "$t/solution:/solution:ro" -v "$t/tests:/tests:ro" bmebench-a-$id:dev bash -ec '
bash /solution/solve.sh
mkdir -p /logs/verifier
python3 -c "import sys; sys.path.insert(0, \"/tests\")
import verify, pyramid, torch
init = pyramid.register
pyramid.LocalField.forward = lambda self,q,k,bias: q.new_zeros((2,6,*q.shape[1:4]))
pyramid.register = lambda a,b,audit: init(a,b,audit=False)
print(verify.main())"
' | tee results/ablate.log
