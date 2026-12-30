#!/bin/bash
set -eu
cd /workspace
sed -i '/# Editable receiver starts here/q' circuit.py
cat /solution/receiver.py >> circuit.py
