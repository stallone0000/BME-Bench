#!/bin/bash
set -eu
cd /workspace
src=$(dirname "$0")
for name in seed pe; do sed -i '/^\/\/ EXTENSION POINT$/q' "$name.cpp"; done
cat "$src/extend.inc" >> seed.cpp
cat "$src/pair.inc" >> pe.cpp
