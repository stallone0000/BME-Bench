#!/bin/sh
set -eu
src=$(dirname "$0")
cp "$src/model.py" "$src/post_process.py" /workspace/
