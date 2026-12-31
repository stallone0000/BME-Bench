#!/bin/bash
set -eu
cd /workspace
for file in layers/ERP_Feature.py models/ERPFeatures.py; do sed -i '/^# === editable extension ===/q' "$file"; done
cat "$(dirname "$0")/joint.py" >> layers/ERP_Feature.py
echo 'def readout(features, state): return state.clip(0,1)' >> models/ERPFeatures.py
