#!/bin/sh
set -eu
cd /workspace
src=$(dirname "$(realpath "$0")")
sed -i '/^def decode_clusters(/,$d' inference.py
cat "$src"/assignment.py >> inference.py
cp "$src"/vessel.py .
