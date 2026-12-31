#!/bin/bash
set -eu
sed -i '/^# Extension boundary/,$ { /boundary/!d; }' model_utils.py
cat /controls/robust.py >>model_utils.py
sed -i 's/return u.copy()/return (reference-low)\/span if span else np.zeros_like(u)/' models.py
