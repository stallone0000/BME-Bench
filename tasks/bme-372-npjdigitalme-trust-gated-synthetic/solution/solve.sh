#!/bin/bash
set -euo pipefail
here=$(dirname "$(realpath "$0")")
cd /workspace
sed -i '/^# === submission ===/q' runner.py
cat "$here/policy.py" >> runner.py
