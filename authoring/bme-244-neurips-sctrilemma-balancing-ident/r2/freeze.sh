#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
id=$(basename "$PWD")
task=$(realpath "../../tasks/$id")
out=$PWD/r2/$1
mkdir "$out"
(cd "$task" && find . -type f | sort | xargs sha256sum) >"$out/manifest.sha256"
/data/shared/envs/harbor-bench/bin/python audit.py
docker build -t "bmebench-a-$id:r2" "$task/environment" > "$out/build.log" 2>&1
date -u > "$out/frozen-at"
python3 -c 'import secrets; print(secrets.randbits(56))' >"$out/seed"
./run-r2.sh oracle "$1-fresh" "$(cat "$out/seed")"
