#!/bin/bash
set -eu
case "$1" in
  nop) ;;
  standalone_bypass) cp /controls/standalone.py /workspace/predict.py ;;
  decoupled_or_static|strong_competent_baseline)
    bash /solution/solve.sh
    if [ "$1" = decoupled_or_static ]; then file=static; else file=strong; fi
    cp /controls/$file.py /workspace/eeg/inference.py ;;
  frequency) bash /solution/solve.sh; cp /controls/frequency.py /workspace/eeg/inference.py ;;
  oracle) bash /solution/solve.sh ;;
  *) exit 2 ;;
esac
