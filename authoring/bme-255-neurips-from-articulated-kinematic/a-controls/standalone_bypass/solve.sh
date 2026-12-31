#!/bin/bash
set -eu
cp /solution/action_utils.py /workspace/standalone.py
sed 's/from action_utils/from standalone/' smoke.py | python3
