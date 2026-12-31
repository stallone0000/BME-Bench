#!/bin/bash
set -eu
cd "$(dirname "$0")"
t="../../tasks/$(basename "$PWD")"
cp "$t"/environment/{geometry,engine,renderer}.py "$t/tests/"
(cd "$t/environment" && sha256sum tracking.py mapping.py > ../tests/starter.sha256)
bash run.sh build
