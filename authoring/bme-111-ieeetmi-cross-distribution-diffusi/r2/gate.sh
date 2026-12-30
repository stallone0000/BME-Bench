#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$(dirname "$PWD")
id=${a##*/}
t=$(dirname "$(dirname "$a")")/tasks/$id
python3 prepare.py
python3 public.py
(cd "$t/environment"; sha256sum -c ../tests/fixed.sha256)
docker build -t "bmebench-a-$id:dev" "$t/environment" >build-final.log 2>&1
docker run --rm --network none --cpus 2 --memory 3g "bmebench-a-$id:dev" bash -ec 'uname -m; id -u; python3 smoke.py'
(cd "$t"; sha256sum environment/* instruction.md task.toml tests/* solution/*) >freeze.sha256
