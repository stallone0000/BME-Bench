#!/bin/bash
set -eu
cp /solution/standalone.py /workspace/
python3 -c "from smoke import c; from standalone import reconstruct; print(reconstruct(c).shape)"
