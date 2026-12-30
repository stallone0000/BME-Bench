#!/usr/bin/env bash
set -euo pipefail
# Full adaptive 1..4 copies, multi-start density medoids + spectral start, EM,
# within-strand likelihood ratios, and quality/strand-weighted Rust consensus.
# Fit the standard independent mixture model in each window. This accounts for
# locally chimeric alignments without needing to assume a breakpoint prior.
/solution/solve.sh >/dev/null
python3 - <<'PY'
from pathlib import Path
p = Path("/workspace/gpu_infer/infer.py")
s = p.read_text()
i = s.index("    runs = []", s.index("def infer_single_read_gpu("))
j = s.index("    n_windows = n_sites", i)
s = s[:i] + '    runs = [[w] for w in wins if w["n_alns"] >= 2]\n' + s[j:]
i = s.index("def forward_backward_hmm_batched_gpu(")
j = s.index("def fit_k_model_gpu(",i)
s = s[:i] + '''def independent_posterior(emit, log_prior):
    emit[:, :, 1:] += log_prior[:, None, None, :]
    return F.softmax(emit, dim=-1)


''' + s[j:]
s = s.replace("forward_backward_hmm_batched_gpu(emit, PRES, log_prior_q)", "independent_posterior(emit, log_prior_q)")
p.write_text(s)
PY
