#!/usr/bin/env bash
set -euo pipefail
# Control 5: strong_competent_baseline_nni
# Full Oracle Python EM + Beta-Binomial + per-cell ADO + CNV balance + per-site FP/artifact LRT
# + exact tree-coupled doublet decomposition, EXCEPT /workspace/src/clt_engine stays starter NNI-only!
cp -r /workspace/src /tmp/starter_src_backup
bash /solution/solve.sh >/dev/null
rm -rf /workspace/src
mv /tmp/starter_src_backup /workspace/src
make -C /workspace/src clean >/dev/null && make -C /workspace/src -j2 >/dev/null
echo "Control 5: strong_competent_baseline_nni installed"
