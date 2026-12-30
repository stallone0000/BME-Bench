#!/bin/bash
set -euo pipefail
a=$(dirname "$(dirname "$(realpath "$0")")")
t=$(realpath "$a/../../tasks/$(basename "$a")")
mkdir -p "$a/repair/harbor"
for agent in oracle nop; do
    harbor run -a "$agent" -p "$t" --jobs-dir "$a/repair/harbor" --job-name "sql-243-repair-$agent" >"$a/repair/harbor/$agent.log" 2>&1 || { tail -35 "$a/repair/harbor/$agent.log"; exit 1; }
    tail -16 "$a/repair/harbor/$agent.log"
done
