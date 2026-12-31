#!/bin/bash
set -euo pipefail
cd /workspace
here=$(dirname "$(realpath "$0")")
sed -i '/^# Extension boundary$/q' model_utils.py
cat "$here/condition.py" >> model_utils.py
sed -i '/^    # Extension boundary$/q' models.py
cat "$here/restore.inc" >> models.py
