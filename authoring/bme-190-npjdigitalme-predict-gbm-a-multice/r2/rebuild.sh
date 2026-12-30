#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/..
id=${PWD##*/}
t=$(realpath "../../tasks/$id")
python3 -B audit2.py
docker build -t "bmebench-a-$id:r2" "$t/environment"
