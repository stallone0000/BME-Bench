#!/bin/bash
set -eu
# Supply a complete out-of-band analysis without changing the integrated modules.
cp /controls/strong_competent_baseline/*.py /tmp/
cp /controls/standalone_bypass/separate.py /workspace/
python3 separate.py
