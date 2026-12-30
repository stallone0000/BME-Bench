#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")/.." && pwd)
id=$(basename "$a")
docker build --platform linux/arm64 -t "bmebench-a-$id:r2" "$(dirname "$(dirname "$a")")/tasks/$id/environment"
