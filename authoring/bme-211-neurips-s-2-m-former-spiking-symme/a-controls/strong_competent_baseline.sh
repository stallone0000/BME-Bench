#!/bin/bash
set -eu
sed -i '/# Editable receiver starts here/q' circuit.py
cat /controls/local.inc >> circuit.py
