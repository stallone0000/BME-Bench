#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$PWD")
docker build -t bmebench-a-$id:r1 "../../tasks/$id/environment"
