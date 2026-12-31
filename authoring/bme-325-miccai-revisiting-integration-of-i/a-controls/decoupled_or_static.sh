#!/bin/bash
set -eu
cat >> dictionary.py <<'PY'

    def evidence(self, pixels, tags, frame_logits):
        import numpy as np
        from scipy.special import softmax
        tag = softmax(-np.nansum(((tags[...,None,:]-np.arange(4)[:,None])/[.7,.45,.8])**2,-1)/2,-1)
        agreement = (softmax(frame_logits,-1)*tag).sum(-1)
        return np.where(np.isnan(tags).all(-1),0,agreement), None
PY
cat >> fusion.py <<'PY'

    def assemble(self, pixels, tags, frame_logits, trust, context):
        import numpy as np
        from itertools import permutations
        from scipy.special import softmax
        a = np.eye(4)[list(permutations(range(4)))]
        scores = np.einsum('bsip,kpi->bsk',frame_logits,a)
        return (softmax(scores,-1) @ a.reshape(24,16)).reshape(*tags.shape[:2],4,4)
PY
