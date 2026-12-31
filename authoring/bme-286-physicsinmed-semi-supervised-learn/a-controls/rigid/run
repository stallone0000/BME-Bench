#!/bin/bash
set -eu
cd /workspace
src="$(dirname "$(realpath "$0")")"
for pair in 'data_load.py recovery' 'model_load.py features'; do
    read -r module body <<< "$pair"
    sed -i '/^        raise NotImplementedError/,$d' "$module"
    cat "$src/$body" >> "$module"
done
python3 smoke.py
