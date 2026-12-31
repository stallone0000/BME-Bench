#!/bin/bash
set -eu
dir=$(dirname "$(realpath "$0")")
cd /workspace
sed -i '/^def track(/,$d' tracking.py
sed -i '/^def update(/,$d' mapping.py
cat "$dir/tracking.py" >> tracking.py
cat "$dir/mapping.py" >> mapping.py
