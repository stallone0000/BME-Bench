#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/..
a=$PWD
t=$(realpath "../../tasks/$(basename "$a")")
python3 handoff.py
(cd "$t"; sha256sum $(find . -type f|sort)) > r2/frozen.sha256
docker build --network=none -t bmebench-a-$(basename "$a"):r2 "$t/environment" > r2/build.log 2>&1
if [ ! -f r2/validation.seed ];then
    python3 -c 'import secrets; print(400000000+secrets.randbelow(500000000))' > r2/validation.seed
fi
cat r2/validation.seed
