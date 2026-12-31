#!/bin/bash
# Install a separate detector with its own entry point.
sed -n '/^cat >>local\/clustering.py/,/^PY$/p' /controls/strong_competent_baseline.sh | sed '1d;$d' >/tmp/body
{ echo 'import numpy as np'; echo 'class Detector:'; cat /tmp/body; } > /workspace/standalone.py
python3 -c 'from standalone import Detector; print(Detector())'
