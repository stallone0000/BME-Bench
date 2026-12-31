#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$PWD")
cd "../../tasks/$id"
for f in CONTRACT.md smoke.py; do
 sha=$(sha256sum environment/"$f" | cut -d' ' -f1)
 sed -i -E "s|(\"$f\": \")[a-f0-9]{64}|\1$sha|" tests/run_verifier.py
done
docker build --network=none -t "bmebench-a-$id:r2" environment
