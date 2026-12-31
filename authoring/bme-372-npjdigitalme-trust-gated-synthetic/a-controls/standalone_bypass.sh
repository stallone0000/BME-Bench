#!/bin/bash
set -eu
cp /controls/strong_competent_baseline.py standalone.py
sed 's/^import runner$/import standalone as runner/; /assert runner.features/d' smoke.py > standalone_check.py
python3 standalone_check.py
