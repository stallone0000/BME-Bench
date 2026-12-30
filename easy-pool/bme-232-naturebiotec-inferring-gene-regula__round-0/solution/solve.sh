#!/bin/bash
set -eu
cd /workspace
src=$(dirname "$(realpath "$0")")
for pair in transfer:fit edges:explain; do
  file=${pair%:*}.py
  sed -i '/^# EDIT BELOW/,$ { /^# EDIT BELOW/!d; }' "$file"
  cat "$src/${pair#*:}.py" >>"$file"
done
