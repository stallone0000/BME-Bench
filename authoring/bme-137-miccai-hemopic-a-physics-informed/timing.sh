#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t="$(dirname "$(dirname "$a")")/tasks/$id"
cd "$a"
trap 'docker rmi -f "bmebench-a-$id:dev" || true' EXIT
docker build -t "bmebench-a-$id:dev" "$t/environment" > build.log 2>&1
for suite in dev blind; do
    ./run.sh oracle "$suite" > "$suite-serial.log" 2>&1
    grep '^reward 1.0$' "$suite-serial.log"
done
python3 -B report.py
