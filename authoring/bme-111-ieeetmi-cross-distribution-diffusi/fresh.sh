#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=${PWD##*/}
t=../../tasks/$id
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp -r "$t/tests" "$tmp/"
sed -i 's/570213+7919\*i/570213+7919*(12+i)/' "$tmp/tests/scans.py"
tar -C "$tmp" -cf - tests | docker run --rm -i --cpus 2 --memory 2800m --memory-swap 2800m --network none -v "$t/solution:/solution:ro" "bmebench-a-$id:dev" bash -ec '
tar -C / -xf -
bash /solution/solve.sh
bash /tests/test.sh
cat /logs/verifier/results.json' > repair/fresh.json
