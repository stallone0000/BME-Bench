#!/bin/bash
set -eu
cd /workspace
src=$(dirname "$0")
for unit in seed.cpp pe.cpp; do sed -i '/^\/\/ EXTENSION POINT$/q' "$unit"; done
cat "$src/../adaptive/model.inc" "$src/../adaptive/search.inc" >> seed.cpp
cat "$src/mass.inc" >> pe.cpp
