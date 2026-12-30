#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p "$1"
cp final/{*.py,*.cpp,*.sha256,*.sh} "$1/"
docker run --rm --cpus 2 --memory 3g --network none -v "$PWD/../b-controls/blind3:/gen:ro" -v "$PWD/generate.py:/generate.py:ro" -v "$PWD/$1:/out" -w /gen bmebench-base-physics-robotics:arm64 python3 /generate.py "$2" >"$1.gen"
sha256sum "$1"/*.json > "$1.sha256"
