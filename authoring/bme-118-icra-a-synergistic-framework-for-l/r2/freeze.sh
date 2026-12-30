#!/bin/bash
set -euo pipefail
a=$(dirname "$(cd "$(dirname "$0")" && pwd)")
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
n=$1
test ! -e "$a/r2/freeze$n.sha256"
cd "$t"
find . -type f -print0 | sort -z | xargs -0 sha256sum > "$a/r2/freeze$n.sha256"
python3 -c 'import secrets;print(10000000+secrets.randbelow(990000000))' > "$a/r2/validation$n.seed"
cat "$a/r2/validation$n.seed"
docker build --network none -t "bmebench-a-$id:r2" environment > "$a/r2/build$n.log" 2>&1
docker image inspect "bmebench-a-$id:r2" --format '{{.Id}} {{.Os}}/{{.Architecture}}' |tee -a "$a/r2/build$n.log"
