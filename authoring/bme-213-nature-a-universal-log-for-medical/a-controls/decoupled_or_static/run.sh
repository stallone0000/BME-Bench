#!/bin/bash
set -eu
cp "$(dirname "$0")"/*.py /workspace/
python3 smoke.py
