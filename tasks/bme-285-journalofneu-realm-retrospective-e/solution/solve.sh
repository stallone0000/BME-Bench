#!/bin/bash
set -euo pipefail
here=$(dirname "$(realpath "$0")")
cd /workspace
for part in encoder probe; do
    sed -i '/^# EDIT BELOW/q' core/$part.py
    cat "$here/$part.py" >> core/$part.py
done
