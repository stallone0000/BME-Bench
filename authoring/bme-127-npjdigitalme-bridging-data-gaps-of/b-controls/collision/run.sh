#!/bin/bash
set -eu
here=$(dirname "$(realpath "$0")")
id=$(basename "$(dirname "$(dirname "$here")")")
tests=$(realpath "$here/../../../../tasks/$id/tests")
for variant in clean helper; do
    docker run --rm --network none --cpus 2 --memory 4g \
        -v "$tests:/tests:ro" -v "$here:/check:ro" -v "$here/../naive:/candidate:ro" \
        "bmebench-b-$id:verify" bash -ec 'bash /candidate/solve.sh; python3 -I /check/check.py "$1"' bash "$variant" > "$here/$variant.json"
    cmp "$here/original.json" "$here/$variant.json"
done
