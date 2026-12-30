#!/bin/bash
set -eu
cd "$(dirname "$0")"
python3 audit.py
python3 verify.py
python3 report.py --ready
