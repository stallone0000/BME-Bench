#!/usr/bin/env bash
set -e
cp /ctrl_src/ctrl3_decoupled_static.py /workspace/ctrl3_decoupled_static.py
python3 - <<'PY'
p = "/workspace/model.py"
raw = open(p, "rb").read()
marker = b"    # BEGIN EDITABLE\n"
prefix = raw[: raw.index(marker) + len(marker)]
tail = b"""    @staticmethod
    def prepare(eeg, maps, calibration):
        from ctrl3_decoupled_static import prepare_impl
        return prepare_impl(eeg, maps, calibration)
"""
open(p, "wb").write(prefix + tail)
PY
