#!/bin/bash
set -euo pipefail
a=$(dirname "$(realpath "$0")")
cd "$a/../.."
t=$PWD/tasks/$(basename "$a")
sha256sum -c "$a/b-controls/frozen.sha256"
cd "$t"
sha256sum -c <(grep -E '^[0-9a-f]{64} ' "$a/PUBLIC-HANDOFF.md")
sha256sum -c "$a/verified/solution.sha256"
tmp=$(mktemp -d)
trap 'unlink "$tmp/show"; unlink "$tmp/observed"; rmdir "$tmp"' EXIT
g++ -std=c++17 -O2 -Ienvironment -Isolution "$a/b-controls/show.cpp" -o "$tmp/show"
(cd tests && python3 -B -c 'import workloads,sys; workloads.generate(sys.stdout)') | "$tmp/show" > "$tmp/observed"
diff -u "$a/verified/panel20.txt" "$tmp/observed"
