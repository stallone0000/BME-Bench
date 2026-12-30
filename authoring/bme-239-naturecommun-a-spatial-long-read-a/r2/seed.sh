#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$(dirname "$PWD")")
mkdir "$1"
cp -a "../../../tasks/$id/tests" "$1/"
seed=${2:-$(python3 -c 'import secrets;print(100000000+secrets.randbelow(900000000))')}
echo "$seed" >"$1/seed"
sed -i "s/base_seed: int = 8159237/base_seed: int = $seed/" "$1/tests/sim.py"
