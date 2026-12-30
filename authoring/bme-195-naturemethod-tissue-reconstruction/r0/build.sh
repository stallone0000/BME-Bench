#!/bin/bash
set -eu
a=$(dirname "$(realpath "$0")")
id=$(basename "$a")
t=$a/../../tasks/$id
cd "$t"
docker build --network none -t "bmebench-a-$id:dev" environment
