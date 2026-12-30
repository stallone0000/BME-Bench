#!/usr/bin/env bash
set -euo pipefail
# Full K=1..4 multi-start global EM. Each query has a single latent copy per fragment.
/solution/solve.sh >/dev/null
python3 - <<'PY'
from pathlib import Path
p = Path("/workspace/gpu_infer/infer.py")
s = p.read_text()
i = s.index('def forward_backward_hmm_batched_gpu(')
j = s.index('def fit_k_model_gpu(',i)
s = s[:i] + '''def global_posterior(emit, present, log_prior):
    total = (emit * present[None, :, :, None]).sum(1)
    total[:, 1:] += log_prior[:, None]
    return F.softmax(total, dim=-1)[:, None].expand_as(emit)


''' + s[j:]
s = s.replace("forward_backward_hmm_batched_gpu(emit, PRES, log_prior_q)", "global_posterior(emit, PRES, log_prior_q)")
p.write_text(s)
PY
