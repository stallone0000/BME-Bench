#!/bin/bash
set -eu
cd /workspace
sed -i '/^    # Editable extension/,$d' registration.py
echo '    # Editable extension' >> registration.py
cat /solution/extension >> registration.py
