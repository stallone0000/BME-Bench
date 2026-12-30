#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -B -c 'from check_results import verify; verify("validation")'
sha256sum --check control-manifest.txt
python3 audit.py
docker rmi -f bmebench-a-bme-168-miccai-tfusoperator-operator-learn:r2 || true
if docker image inspect bmebench-a-bme-168-miccai-tfusoperator-operator-learn:r2 >/dev/null 2>&1; then exit 1; fi
echo 'PASS. Docker tag absent.'
