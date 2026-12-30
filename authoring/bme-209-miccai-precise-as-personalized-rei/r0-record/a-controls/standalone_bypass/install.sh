#!/bin/sh
set -eu
cd "$(dirname "$0")"
cp -r /workspace/afa /workspace/standalone
cp study.py exam.py /workspace/standalone/
