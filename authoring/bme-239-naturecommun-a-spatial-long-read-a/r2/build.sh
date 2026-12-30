#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$(dirname "$PWD")")
docker build -t bmebench-a-$id:r2 "../../../tasks/$id/environment"
