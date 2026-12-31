#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test ! -e validation-seed
id=bme-244-neurips-sctrilemma-balancing-ident
task=$(realpath "../../../../tasks/$id")
(cd "$task"; find . -type f | sort | xargs sha256sum) > frozen.sha256
docker build -t "bmebench-a-$id:r1" "$task/environment" >build.log 2>&1
docker image inspect "bmebench-a-$id:r1" --format '{{.Id}} {{.Architecture}}' | tee image.txt
python3 -c 'import secrets;print(100000000+secrets.randbelow(900000000))' | tee validation-seed
