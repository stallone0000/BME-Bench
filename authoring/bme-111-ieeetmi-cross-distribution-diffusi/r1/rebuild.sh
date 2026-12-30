#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")/.." && pwd)
id=${a##*/}
cd "$a/../../tasks/$id"
sha256sum environment/* instruction.md task.toml tests/* solution/* > "$a/r1/freeze.sha256"
docker build -t "bmebench-a-$id:r1" environment >"$a/r1/build.log" 2>&1
docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}}' "bmebench-a-$id:r1" | tee "$a/r1/image-id.txt"
docker run --rm --network none --cpus 2 --cpuset-cpus 5-9,15-19 --memory 4g -v "$PWD/tests:/tests:ro" -v "$PWD/solution:/solution:ro" -v "$a/r1:/audit:ro" "bmebench-a-$id:r1" bash -ec '
python3 smoke.py
bash /solution/solve.sh
python3 smoke.py
python3 /audit/audit.py 792511 $(cat /audit/fresh-seed)' | tee "$a/r1/audit.log"
