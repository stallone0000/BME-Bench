#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=${PWD##*/}
t=../../tasks/$id
python3 calibrate.py 0.044 0.0985 0.0258 0.00888 0.0059 0.0755 0.145 0.0366 0.0133 0.00962
python3 handoff.py
(cat PUBLIC-HANDOFF.md logs/private.sha256; sha256sum a-controls/stress check; echo 'Unseen seed 3033039455 = fourth 32-bit word of SHA-256 of UTF-8 task ID, big-endian') > logs/repair/release/freeze
docker build -t bmebench-a-$id:dev "$t/environment" > logs/repair/release/build 2>&1
