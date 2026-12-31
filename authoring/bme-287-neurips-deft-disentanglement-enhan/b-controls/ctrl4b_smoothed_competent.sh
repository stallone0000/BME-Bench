#!/usr/bin/env bash
set -e
cp /ctrl_src/ctrl4b_smoothed_competent.py /workspace/ctrl4b_smoothed_competent.py
python3 - <<'PY'
p = "/workspace/model.py"
raw = open(p, "rb").read()
marker = b"    # BEGIN EDITABLE\n"
prefix = raw[: raw.index(marker) + len(marker)]
tail = b"""    @staticmethod
    def prepare(eeg, maps, calibration):
        from ctrl4b_smoothed_competent import prepare_impl
        return prepare_impl(eeg, maps, calibration)
"""
open(p, "wb").write(prefix + tail)
PY
