#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
label=$1
if [ -n "${3:-}" ]; then export SRC="$PWD/../a-controls/$3"; fi
./docker.sh bash -ec '
 if test "$1" != "original"; then
    sed -i "s/master_seed: int = 20260321/master_seed: int = $1/;s/seed: int = 91827364/seed: int = $((1+$1))/" /tests/workloads.py
 fi
 /tests/test.sh >&2
 cat /sys/fs/cgroup/memory.peak >&2 || true
 cat /logs/verifier/results.json
' -- "${2:-original}" > "$label.json" 2> "$label.log"
cat "$label.log"
