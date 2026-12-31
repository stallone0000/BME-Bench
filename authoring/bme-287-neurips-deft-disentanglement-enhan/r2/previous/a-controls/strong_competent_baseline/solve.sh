#!/bin/bash
set -eu
base=$(dirname "$(realpath "$0")")
cd /workspace
cp "$base/estimator.py" .
sed -i '/^    # BEGIN EDITABLE/q' model.py
cat >> model.py <<'PY'
    @staticmethod
    def prepare(eeg, maps, calibration):
        from estimator import prepare
        return prepare(eeg, maps, calibration)
PY
