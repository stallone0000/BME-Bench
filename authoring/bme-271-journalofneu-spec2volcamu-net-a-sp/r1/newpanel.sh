#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")/.." && pwd)
t="$a/../../tasks/$(basename "$a")"
testdir="$a/r1/$1"
mkdir "$testdir"
cp "$t/tests/"* "$testdir/"
seed=$(python3 -c 'import secrets; print(secrets.randbits(32))')
echo "$seed" > "$a/r1/$1.seed"
sed -i "s/seed_tag=169451823/seed_tag=$seed/" "$testdir/workloads.py"
