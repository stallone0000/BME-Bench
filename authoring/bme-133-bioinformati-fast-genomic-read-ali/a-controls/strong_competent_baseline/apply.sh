#!/bin/bash
set -eu
cd /workspace
src=$(dirname "$0")
for unit in seed.cpp pe.cpp; do sed -i '/^\/\/ EXTENSION POINT$/q' "$unit"; done
cat "$src/model.inc" "$src/search.inc" >> seed.cpp
sed "s/\\.0024\\*z/${1:-.0024}*z/" "$src/select.inc" >> pe.cpp
