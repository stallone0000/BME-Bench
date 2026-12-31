#!/bin/bash
set -eu
cd /workspace
source_dir="$(dirname "$(realpath "$0")")"
for file in model.py transport.py; do sed -i "/# EDIT BELOW/q" "$file"; done
cat "$source_dir/spatial.inc" >>model.py
cat "$source_dir/temporal.inc" >>transport.py
