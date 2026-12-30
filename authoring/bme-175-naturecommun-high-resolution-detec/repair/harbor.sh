#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")/.." && pwd)
id=$(basename "$a")
t=$(cd "$a/../../tasks/$id" && pwd)
cd "$a/repair"
for agent in nop oracle; do
    /data/shared/envs/harbor-bench/bin/harbor run -p "$t" -a "$agent" -e docker --force-build --delete --jobs-dir "$PWD/jobs" --job-name "$agent" -q
done
