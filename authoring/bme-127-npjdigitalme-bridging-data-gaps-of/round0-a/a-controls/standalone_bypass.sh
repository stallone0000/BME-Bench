#!/bin/bash
set -eu
cd /workspace
cp /controls/strong.py /workspace/standalone.py
cp /controls/encoder.py /workspace/encoder.py
sed -e 's/from models.replay/from encoder/' -e 's/from dataset.replay/from standalone/' smoke.py > standalone_smoke.py
python3 standalone_smoke.py
