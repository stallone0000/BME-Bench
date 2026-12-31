#!/bin/bash
set -eu
sed -i '/^# Extension boundary/,$ { /boundary/!d; }' model_utils.py
cat /controls/robust.py >>model_utils.py
sed -i '/^    # Extension boundary/,$ { /boundary/!d; }' models.py
cat /controls/align.inc >>models.py
