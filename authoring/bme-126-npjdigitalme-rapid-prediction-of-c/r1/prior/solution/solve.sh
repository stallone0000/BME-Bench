#!/bin/bash
set -eu
src=$(dirname "$(realpath "$0")")
cd /workspace
for f in integral_transform.py predict.py; do sed -i '/# EDIT BELOW/q' "$f"; done
cat "$src/edges.inc" >> integral_transform.py
cat "$src/"{inverse,forward,fit}.inc >> predict.py
