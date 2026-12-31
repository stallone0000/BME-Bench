#!/bin/bash
set -eu
here=$(dirname "$(realpath "$0")")
cd /workspace
sed -i '/^# === INVERSE ===$/q' model.py
cat "$here/inverse.py" >> model.py
