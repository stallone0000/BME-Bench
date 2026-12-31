#!/bin/bash
set -eu
cp /controls/standalone.py /workspace/standalone.py
python3 -c 'import standalone; print(standalone.pipenet.reconstruct)'
