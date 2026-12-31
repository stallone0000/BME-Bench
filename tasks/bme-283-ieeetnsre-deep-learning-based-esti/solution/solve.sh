#!/bin/bash
set -eu
cd /workspace
dir=$(dirname "$(realpath "$0")")
python3 "$dir/install.py" "$dir/repair.py"
