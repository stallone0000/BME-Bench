#!/bin/bash
set -eu
install -m 0644 /control/standalone.py /workspace/standalone.py
python3 -m py_compile /workspace/standalone.py
