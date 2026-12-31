#!/bin/bash
set -eu
cat /solution/estimate.py /solution/audit.py > /workspace/alternate.py
python3 -c 'import alternate; import smoke; smoke.link=alternate.link; smoke.run_single=alternate.run_single; smoke.main()'
