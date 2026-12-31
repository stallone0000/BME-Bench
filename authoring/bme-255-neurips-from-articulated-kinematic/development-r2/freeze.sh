#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
id=${PWD##*/}
task=../../tasks/$id
./audit.sh
(cd "$task"; find . -type f | sort | xargs sha256sum) > r2-results/freeze.sha256
docker build -t "bmebench-a-$id:r2" "$task/environment" >r2-results/build.log 2>&1
docker image inspect "bmebench-a-$id:r2" -f '{{.Id}} {{.Architecture}} {{.Os}}' >>r2-results/build.log
python3 -c 'import secrets; print(secrets.randbits(48))' >r2-results/holdout-seed
