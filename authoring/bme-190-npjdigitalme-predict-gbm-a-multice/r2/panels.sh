#!/bin/bash
set -eu
cd "$(dirname "$0")"/..
for run in 1 2; do
    if [[ $1 == fresh ]]; then
        bash run2.sh oracle fresh$run fresh
    else
        bash run2.sh oracle "$1-$run" "$1"
    fi
done
