#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
a=$(dirname "$PWD")
id=$(basename "$a")
t=$(realpath "$a/../../tasks/$id")
docker build --network none -t "bmebench-a-$id:dev" "$t/environment" >build-validated.log 2>&1
for suffix in '' 2; do
    bash run.sh "dev$suffix" oracle &
    for pair in a:21451109 b:61737944 c:93028451; do
        bash run.sh "stress${pair%:*}$suffix" oracle "$t/tests" "${pair#*:}" &
    done
    wait
done
