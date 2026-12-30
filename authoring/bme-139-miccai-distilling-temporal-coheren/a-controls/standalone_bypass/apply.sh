#!/bin/bash
set -eu
here=$(dirname "$(realpath "$0")")
cp "$here/external.py" /workspace/external.py
printf 'from external import calibrate\n' > /workspace/src/pipeline.py
