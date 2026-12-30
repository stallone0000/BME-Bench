#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
t=$(dirname "$(dirname "$a")")/tasks/$(basename "$a")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
g++ -std=c++17 -O3 -I"$t/environment" "$a/r2-bound.cpp" -o "$tmp/bound"
for seed in 705832 583761944 420096137; do
  echo "seed $seed"
  sed "s/BASE_SEED = 705832/BASE_SEED = $seed/" "$t/tests/gen_workloads.py" > "$tmp/gen.py"
  python3 -B "$tmp/gen.py" "$tmp" >/dev/null
  "$tmp/bound" < "$tmp/suite12.in"
done
