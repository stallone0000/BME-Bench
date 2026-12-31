#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$PWD")
docker build --network none -t "bmebench-a-$id:r1" "../../tasks/$id/environment"
