#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$PWD")
task=$(realpath "../../tasks/$id")
docker build -q -t "bmebench-a-$id:dev" "$task/environment" > runs/build.log
oracle_pair() {
    for n in 1 2; do
        ./run.sh oracle "$2" > "runs/$1$n.log" 2>&1
    done
}
oracle_pair dev 301
oracle_pair holdout "$(cat runs/holdout.seed)"
oracle_pair fresh "$(cat runs/fresh.seed)"
