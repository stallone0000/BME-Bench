#!/bin/bash
set -eu
here=$(dirname "$(realpath "$0")")
cd /workspace
sed -i '/^# === TRACKING EXTENSION ===/q' action_utils.py
cat "$here/tracker.py" >>action_utils.py
