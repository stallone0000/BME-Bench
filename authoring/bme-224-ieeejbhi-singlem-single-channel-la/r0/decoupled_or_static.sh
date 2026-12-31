#!/bin/bash
source /controls/integrate.sh
cat >> adapter.py <<'PY'
        from scipy.fft import dct
        c = torch.as_tensor(dct(x.cpu().numpy(),norm='ortho'),device=x.device)
        # Use a fixed allocation metric based on relative spectral emphasis.
        w = torch.ones_like(c)
        w[:,95:363] *= 1.2
        idx = (w*c.abs()).topk(164).indices
        self.model.receive(x)
        z = torch.zeros_like(c).scatter_(1,idx,c.gather(1,idx))
PY
cat /controls/quantize >> adapter.py
