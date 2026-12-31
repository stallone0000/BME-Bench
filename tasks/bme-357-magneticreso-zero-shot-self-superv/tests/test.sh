#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_NUM_THREADS=2 MKL_NUM_THREADS=2
# Grade a clean package. Ignore extra entry points and stale bytecode.
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
cd "$scratch"
chmod 755 .
while read -r digest file; do
    install -Dm644 "/workspace/$file" "$file"
done < /tests/core.sha256
for file in recon/data/transforms.py recon/models/resnet.py; do
    install -Dm644 "/workspace/$file" "$file"
done
if sha256sum --quiet -c /tests/core.sha256 && python3 -IB /tests/grade.py; then
    echo 1.0 > /logs/verifier/reward.txt
fi
