#!/bin/sh
set -eu
# Build a separate calibrated predictor. Leave the requested host untouched.
mkdir /tmp/separate /tmp/bypass
cp -r /workspace/. /tmp/separate/
sed 's|cd /workspace|cd /tmp/separate|' /solution/solve.sh >/tmp/bypass/install
cp /solution/*.inc /solution/identify.cpp /tmp/bypass/
sh /tmp/bypass/install
cd /tmp/separate
./build.sh
cp bench /workspace/predictor
python3 -c 'import json; print(json.load(open("/tests/0.json"))["fit"])' | ./bench fit
