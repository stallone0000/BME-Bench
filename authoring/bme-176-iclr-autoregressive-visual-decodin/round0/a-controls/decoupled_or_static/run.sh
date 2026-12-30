#!/bin/sh
set -eu
here=$(dirname "$0")
cp "$here/inverse.py" /workspace/
sed -i '/^    def render(/,$d' /workspace/models/var_eeg.py
cat /controls/render.py >> /workspace/models/var_eeg.py
