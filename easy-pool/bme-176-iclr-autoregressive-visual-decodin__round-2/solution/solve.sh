#!/bin/sh
set -eu
here=$(dirname "$(readlink -f "$0")")
cd /workspace
cp "$here/inverse.py" inverse.py
sed -i '/^    # Extension point./q' models/var_eeg.py
cat "$here/render.py" >> models/var_eeg.py
