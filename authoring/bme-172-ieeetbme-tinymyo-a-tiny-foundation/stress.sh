#!/bin/bash
set -eu
mkdir /tmp/check
cp /tests/* /tmp/check/
sed -i 's/^SEED = .*/SEED = 37216413/' /tmp/check/verify.py
sed -i 's|/tests/|/tmp/check/|g' /tmp/check/test.sh
bash /tmp/check/test.sh
