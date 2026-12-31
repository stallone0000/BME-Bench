#!/bin/bash
set -eu
cp /controls/strong_competent_baseline.py /workspace/control.py
sed -i '/raise NotImplementedError/,$d' networks.py
cat >> networks.py <<'PY'
        from control import estimate
        return estimate(raw, valid, m0, offsets, navigator, calibration, sigma)
PY
