#!/bin/bash
set -eu
cd /workspace
sed -i '/^# === EXTENSION ===$/q' core/rcmodel.py
sed -i '/^# === EXTENSION ===$/q' core/selector.py
cat /controls/"$1".py >>core/rcmodel.py
cat /controls/planner.py >>core/selector.py
