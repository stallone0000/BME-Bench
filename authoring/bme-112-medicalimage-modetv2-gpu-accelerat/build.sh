#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$PWD")
cd "../../tasks/$id/environment"
docker build --network none -t bmebench-a-$id:dev .
