#!/bin/bash
set -eu
cd /workspace
src=$(dirname "$0")
for unit in seed.cpp pe.cpp; do sed -i '/^\/\/ EXTENSION POINT$/q' "$unit"; done
cat "$src/model.inc" "$src/search.inc" >> seed.cpp
cat "$src/adaptive.inc" >> pe.cpp
