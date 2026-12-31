#!/bin/bash
set -eu
cd /workspace
here=$(dirname "$(realpath "$0")")
sed -i '/^# Extension boundary/,$ { /boundary/!d; }' model_utils.py
cat "$here/condition.py" >> model_utils.py
sed -i '/^    # Extension boundary/,$ { /boundary/!d; }' models.py
cat "$here/restore.inc" >> models.py
