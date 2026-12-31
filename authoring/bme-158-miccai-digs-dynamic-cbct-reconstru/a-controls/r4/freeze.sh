#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$(realpath ../..)")
t=$(realpath "../../../../tasks/$id")
test ! -e unseen
python3 lock.py install
python3 audit.py
(cd "$t"; sha256sum solution/solve.sh instruction.md task.toml environment/CONTRACT.md tests/*) > frozen.sha256
date -u > frozen.time
docker build -t "bmebench-a-$id:dev" "$t/environment" > build.log 2>&1
docker image inspect --format '{{.Id}} {{.Architecture}}' "bmebench-a-$id:dev" > final-image.txt
python3 cohort.py unseen
python3 verify.py
