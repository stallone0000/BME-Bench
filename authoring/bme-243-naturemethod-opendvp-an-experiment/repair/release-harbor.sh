#!/bin/bash
set -euo pipefail
a=$(dirname "$(dirname "$(realpath "$0")")")
t=$(realpath "$a/../../tasks/$(basename "$a")")
mkdir -p "$a/repair/release-harbor"
for agent in oracle nop; do
    harbor run -a "$agent" -p "$t" --jobs-dir "$a/repair/release-harbor" --job-name "sql-243-repair-$agent" >"$a/repair/release-harbor/$agent.log" 2>&1 || { tail -35 "$a/repair/release-harbor/$agent.log"; exit 1; }
    tail -16 "$a/repair/release-harbor/$agent.log"
done
