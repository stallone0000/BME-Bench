#!/bin/bash
cp /control/estimate.py /workspace/standalone.py
cd /workspace
sed 's/from modules import PosteriorEncoder/from standalone import recover/;s/PosteriorEncoder()(case)/recover(case)/' smoke.py | python3
