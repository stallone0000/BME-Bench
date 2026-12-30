#!/bin/bash
set -eu
cp /solution/{cluster,consensus}.py /tmp/
cp /solution/separate.py /workspace/
python3 separate.py
