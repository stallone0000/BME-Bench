#!/bin/bash
set -eu
cp /controls/strong_competent_baseline.py /workspace/implementation.py
sed -i '/^    # BEGIN EDITABLE/q' /workspace/model.py
cat >> /workspace/model.py <<'PY'
    @staticmethod
    def prepare(eeg, maps, calibration):
        from implementation import prepare
        return prepare(eeg, maps, calibration)
PY
