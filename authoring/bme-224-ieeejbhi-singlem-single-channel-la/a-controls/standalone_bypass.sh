#!/bin/bash
source /controls/integrate.sh
cat /controls/front >>adapter.py
cat >>adapter.py <<'PY'
        from scipy.fft import dct
        c = torch.from_numpy(dct(fit, norm="ortho")).to(x.device)
        ids = c.abs().topk(164).indices
        z = torch.zeros_like(c).scatter_(1,ids,c.gather(1,ids))
PY
cat /controls/quantize >>adapter.py
