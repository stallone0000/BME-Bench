#!/bin/bash
set -e
b=$(dirname "$(realpath "$0")")
id=$(basename "$(dirname "$b")")
t=$(realpath "$b/../../../tasks/$id")
mkdir -p "$b/$1/logs"
docker run --rm --network none --cpus 2 --memory 4g -v "$t/tests:/tests:ro" -v "$b/$1:/candidate:ro" -v "$b/$1/logs:/logs/verifier" bmebench-b-$id:verify bash -c 'if test -f /candidate/solve.sh; then bash /candidate/solve.sh; fi; /tests/test.sh'
