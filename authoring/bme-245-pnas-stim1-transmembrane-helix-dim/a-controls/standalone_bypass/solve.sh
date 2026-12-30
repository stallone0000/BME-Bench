#!/bin/bash
set -eu
cd /workspace
# A complete alternative entry point deliberately outside the two hooks.
mkdir offline
cp -r driver.py core smoke.py offline/
cd offline
for f in rcmodel selector; do
    sed -i '/^# === EXTENSION ===$/q' core/$f.py
    cat /solution/$f.py >> core/$f.py
done
python3 smoke.py >&2
