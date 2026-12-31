#!/bin/bash
set -euo pipefail
sol=$(dirname "$(realpath "$0")")
cd /workspace
sed -i '/^    def refine/,$d' networks.py
cat "$sol/refine.py" >> networks.py
