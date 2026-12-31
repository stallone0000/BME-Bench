#!/bin/bash
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
cd /workspace
sed -i '/^# Editable section/,$d' prepare.py
echo '# Editable section' >> prepare.py
cat "$here/restore.py" >> prepare.py
cp "$here/fusion.py" fusion.py
