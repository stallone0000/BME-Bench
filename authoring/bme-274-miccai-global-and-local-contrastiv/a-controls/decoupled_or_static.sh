#!/bin/bash
set -eu
sed -i 's/raise NotImplementedError.*/return mean_heartbeat/' form_ed_ed_patches.py
sed -i '/raise NotImplementedError/d' EmbeddingsReduction.py
cat >>EmbeddingsReduction.py <<'PY'
        # Whole template regression, one calibration motion profile per site.
        n = len(target)
        x = local.double()
        x = (x - x.mean(1,keepdim=True)).flatten(1)
        x = torch.nn.functional.normalize(x)
        K = x@x[:n].T
        size = target[:,0].double()
        base = size.mean(0)
        w = torch.linalg.solve(K[:n]+.12*torch.eye(n),size-base)
        ed = (base+K[n:]@w).clamp(15,34)
        profile = (target/target[:,:1]).mean(0)
        return ed[:,None]*profile[None]
PY
