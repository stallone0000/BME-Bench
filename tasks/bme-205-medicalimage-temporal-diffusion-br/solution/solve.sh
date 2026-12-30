#!/bin/bash
set -euo pipefail
cd /workspace
src=$(dirname "$(realpath "$0")")
sed -i '/^# === extension ===/q' bolus_simulation.py
sed -i '/^# === extension ===/q' inference.py
cat "$src/transport.py" >> bolus_simulation.py
cat "$src/reconstruction.py" >> inference.py
