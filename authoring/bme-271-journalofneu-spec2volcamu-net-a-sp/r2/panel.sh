#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")/.." && pwd)
t=$(realpath "$a/../../tasks/$(basename "$a")")
test ! -e "$a/r2/$1"
test ! -e "$a/r2/$1.seed"
cp -r "$t/tests" "$a/r2/$1"
seed=$(python3 -c 'import secrets; print(secrets.randbits(32))')
echo "$seed" > "$a/r2/$1.seed"
sed -i "s/base_seed: int = 75239881/base_seed: int = $seed/" "$a/r2/$1/generator.py"
