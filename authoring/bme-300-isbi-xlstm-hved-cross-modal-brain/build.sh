#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$PWD")
cd "../../tasks/$id"
python3 "../../authoring/$id/freeze.py"
docker build --network=none -t "bmebench-a-$id:dev" environment
