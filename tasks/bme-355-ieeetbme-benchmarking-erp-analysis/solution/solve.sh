#!/bin/bash
set -eu
cd /workspace
d=$(dirname "$(realpath "$0")")
for file in layers/ERP_Feature.py models/ERPFeatures.py; do sed -i '/^# === editable extension ===/q' "$file"; done
cat "$d/inverse.py" >> layers/ERP_Feature.py
cat "$d/decoder.py" >> models/ERPFeatures.py
