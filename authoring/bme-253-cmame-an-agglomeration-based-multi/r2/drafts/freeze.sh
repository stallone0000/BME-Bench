#!/bin/bash
set -eu
cd "$(dirname "$0")"
a=$(dirname "$PWD")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
(cd "$t" && sha256sum environment/* instruction.md task.toml solution/* tests/*) > freeze.sha256
docker build -t bmebench-a-$id:r2 "$t/environment" > build-final.log 2>&1
python3 -c 'import secrets;print(secrets.randbits(32))' > held.seed
