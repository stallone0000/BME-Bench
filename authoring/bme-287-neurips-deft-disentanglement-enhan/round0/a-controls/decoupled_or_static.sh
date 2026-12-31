#!/bin/bash
set -eu
cp /controls/decoupled_or_static.py /workspace/implementation.py
sed -i '/^    # BEGIN EDITABLE/q' /workspace/model.py
cat >> /workspace/model.py <<'PY'
    @staticmethod
    def prepare(eeg, maps, calibration):
        from implementation import prepare
        return prepare(eeg, maps, calibration)
PY
