#!/bin/bash
set -eu
cd /workspace/processing
cat "$(dirname "$0")/alignment.py" >> registration.py
cat "$(dirname "$0")/extract.py" >> spot_decoding.py
