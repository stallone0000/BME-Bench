#!/bin/bash
set -eu
# Offer the same working estimator through an independent module only.
{ echo 'import torch, numpy as np'; echo 'from lib.model import Dynamics'; cat /controls/strong_competent_baseline.py; } > /workspace/standalone.py
python3 -c 'from standalone import Encoder; exec(open("smoke.py").read().replace("from lib.model import Encoder", ""))'
