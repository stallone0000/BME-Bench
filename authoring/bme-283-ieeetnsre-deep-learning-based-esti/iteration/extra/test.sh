#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
if python3 -I -c 'import sys,runpy;sys.path.insert(0,"/tests");runpy.run_path("/tests/check.py",run_name="__main__")'; then
    echo 1.0 > /logs/verifier/reward.txt
fi
