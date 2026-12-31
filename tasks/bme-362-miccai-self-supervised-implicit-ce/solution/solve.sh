#!/bin/bash
set -eu
cd /workspace
cp "$(dirname "$(realpath "$0")")/inverse.py" .
sed -i '/raise NotImplementedError/,$d' networks.py
cat >> networks.py <<'PY'
        from inverse import estimate
        return estimate(raw, valid, m0, offsets, navigator, calibration, sigma)
PY
