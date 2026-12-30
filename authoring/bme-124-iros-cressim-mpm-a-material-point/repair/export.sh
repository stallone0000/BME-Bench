#!/bin/bash
set -eu
cd "$(dirname "$0")"
a=$(dirname "$PWD")
id=$(basename "$a")
t=$a/../../tasks/$id
dest=$t/tests
src=/records/preblind-tests/data
if [[ $# -gt 0 ]]; then
    src=/records/repair/pool
    dest=$PWD/stress
    mkdir -p "$dest"
    cp "$t"/tests/{grade.py,test.sh,fixed.sha256,observer.cpp} "$dest"
fi
docker run --rm --network none --memory=2800m --cpus=2 -v "$a:/records:ro" -v "$dest:/out" "bmebench-a-$id:dev" python3 /records/repair/export.py "$src" "$@"
(cd "$dest"; sha256sum * ) > "$PWD/$(basename "$dest").sha256"
