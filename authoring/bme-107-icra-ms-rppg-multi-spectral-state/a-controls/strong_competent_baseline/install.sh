#!/bin/sh
set -eu
cd /workspace
cp /candidate/method.py .
sed -i 's/return np.zeros((160, 4), dtype=np.float64)/from method import extract\n    return extract(sample)/' loader.py
sed -i 's/return np.full(120, 75., dtype=np.float64)/from method import track\n        return track(pulse)/' reader.py
