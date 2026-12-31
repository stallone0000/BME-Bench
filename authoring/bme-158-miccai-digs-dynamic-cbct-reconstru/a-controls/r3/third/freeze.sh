#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
id=$(basename "$(realpath ../..)")
t=$(realpath "../../../../tasks/$id")
python3 lock.py pilot variation ../initial/unseen1 ../second/unseen1 install
python3 audit.py
(cd "$t"; sha256sum solution/solve.sh task.toml environment/CONTRACT.md tests/*) > frozen.sha256
date -u > frozen.time
docker build -t bmebench-a-$id:dev "$t/environment" > build.log 2>&1
python3 cohort.py unseen
./run.sh oracle dev1
./run.sh oracle dev2
./run.sh oracle unseen1 "$PWD/unseen"
./run.sh oracle unseen2 "$PWD/unseen"
