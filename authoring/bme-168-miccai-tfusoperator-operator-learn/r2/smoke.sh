#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
T=../../../tasks/bme-168-miccai-tfusoperator-operator-learn
docker run --rm --network none --cpus 2 --memory 3072m --memory-swap 3072m -v "$(realpath "$T/solution"):/root/setup:ro" bmebench-a-bme-168-miccai-tfusoperator-operator-learn:r2 bash -ec '
bash /root/setup/solve.sh
python3 -c "import os; os.setgroups([]); os.setgid(65534); os.setuid(65534); os.execlp(\"python3\",\"python3\",\"smoke.py\")"'
