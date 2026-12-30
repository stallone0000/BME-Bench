#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
docker run --rm --network none --cpus=2 --memory=3g --memory-swap=3g -i -v "$t/tests:/tests:ro" bmebench-a-$id:r2 python3 -B - "$(cat "$a/r2/validation$1.seed")" < "$a/r2/check.py"
