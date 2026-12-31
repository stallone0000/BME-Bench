#!/bin/bash
set -eu
cp -r /tests /tmp/fresh
sed -i 's/SEED = 345$/SEED = 93318648/' /tmp/fresh/verify.py
sed -i 's|/tests/verify|/tmp/fresh/verify|' /tmp/fresh/test.sh
bash /tmp/fresh/test.sh
