#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=bme-289-ieeejbhi-improving-medical-visual
t=../../../tasks/$id
(cd "$t"; sha256sum environment/* instruction.md solution/solve.sh task.toml tests/*) > frozen.sha256
docker build -t bmebench-a-$id:r1 "$t/environment" >build.log 2>&1
python3 -c 'import secrets;print(secrets.randbelow(2000000000)+10000000)' > validation.seed
