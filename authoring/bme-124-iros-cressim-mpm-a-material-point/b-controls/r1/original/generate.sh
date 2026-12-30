#!/bin/bash
set -eu
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
cp -r /workspace/. "$d/"
cd "$d"
sed -i '/^\/\/ Extension point/,$d' core/{constitutive_models,mpm_rigid_contact}.h
cat /tests/reference.inc >> operators.cpp
cp /tests/observer.cpp .
./build.sh
python3 /tests/generate.py
