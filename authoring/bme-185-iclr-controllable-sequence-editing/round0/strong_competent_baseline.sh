#!/bin/bash
set -e
bash /solution/solve.sh
sed -i '/^def modes/,/^def recover/{ /^def recover/!d; };s/if iteration in (0,2): s=/s=/' inverse.py
cat /controls/strong_competent_baseline.py >> inverse.py
