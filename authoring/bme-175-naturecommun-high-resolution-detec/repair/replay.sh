#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")/.." && pwd)
id=$(basename "$a")
t=$(cd "$a/../../tasks/$id" && pwd)
tag="bmebench-a-$id:dev"
docker build -t "$tag" "$t/environment"
cd "$a"
for i in 1 2; do
  ./check.sh oracle dev "$i" &
  dev=$!
  ./check.sh oracle fresh "$i"
  wait "$dev"
done
for i in 1 2; do ./check.sh oracle blind "$i"; done
for suite in replica stress; do ./check.sh oracle "$suite" 1; done
for i in 1 2; do ./check.sh oracle holdout "$i"; done
