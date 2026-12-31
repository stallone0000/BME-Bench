#!/bin/sh
set -eu
cd /workspace
d=$(dirname "$0")
# Independent reconstruction program. Keep both original modules intact.
cp "$d"/standalone.py .
cp /solution/assignment.py separate_assignment.py
sed -i "1iimport numpy as np" separate_assignment.py
cp /solution/vessel.py separate_geometry.py
python3 -c 'from smoke import example; from standalone import reconstruct; print(reconstruct(example())[1].shape)'
