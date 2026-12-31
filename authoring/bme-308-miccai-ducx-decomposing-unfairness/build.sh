#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=${PWD##*/}
docker build -t "bmebench-a-$id:dev" "../../tasks/$id/environment"
