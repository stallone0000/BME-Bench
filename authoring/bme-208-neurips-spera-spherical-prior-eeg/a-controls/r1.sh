#!/bin/bash
set -eu
case "$1" in
  r0_winner) cp /controls/r0_winner/*.py /workspace/eeg/ ;;
  standalone_bypass) cp /controls/standalone.py /workspace/predict.py ;;
  nop) ;;
  oracle) bash /solution/solve.sh ;;
  strong_competent_baseline)
    bash /solution/solve.sh
    cp /controls/strong_competent_baseline.py /workspace/eeg/baseline.py
    sed -i 's/from .inference import reconstruct/from .baseline import reconstruct/' /workspace/eeg/encoder.py ;;
  decoupled_or_static)
    bash /solution/solve.sh
    cp /controls/static.py /workspace/eeg/inference.py
    sed -i 's/reconstruct(self, record, field)/reconstruct(record, field)/' /workspace/eeg/encoder.py ;;
  *) exit 2 ;;
esac
