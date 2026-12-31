#!/bin/bash
set -euo pipefail
cd /workspace
for part in encoder probe; do
    sed -i '/^# EDIT BELOW/q' core/$part.py
    cat "$(dirname "$0")/$part.py" >> core/$part.py
done
