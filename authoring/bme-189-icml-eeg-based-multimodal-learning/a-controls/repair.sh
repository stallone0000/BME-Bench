#!/bin/bash
set -eu
cd /workspace
cp /controls/engine.py inference.py
cp /controls/replay.py .
python3 - <<'PY'
from pathlib import Path
p = Path('nets/HMultimodalNet.py')
text = p.read_text().replace('return 2 * self.manifold.k + 2 * inner_products',
    '''k = self.manifold.k
        return -k * torch.acosh((-inner_products/k).clamp_min(1)).square()''')
text = text.replace('raise NotImplementedError("Implement packet recovery")',
    '''from inference import recover
        from replay import compress
        return compress(case, recover(case), bank)''')
p.write_text(text)
p = Path('lib/lorentz/manifold.py')
p.write_text(p.read_text().split('    def mid_point')[0] + '''
    def mid_point(self, x, w=None, eps=1e-8):
        k = self.k
        reduce = w is None
        if w is None:
            w = torch.ones_like(x[..., :1, 0]).unsqueeze(-1).expand(*x.shape[:-2],1,x.size(-2))
        w = w / w.sum(-1,keepdim=True)
        if x.size(-2) == 2:
            a,b = x.unbind(-2)
            r = torch.acosh((-self.inner(a,b)/k).clamp_min(1)).unsqueeze(-2)
            u = torch.sinh(r*w)/torch.sinh(r).clamp_min(1e-16)
            value = torch.where(r < 1e-8,w,u) @ x
        else:
            def project(z):
                return z * (k / -self.inner(z,z)).sqrt()
            value = project(w @ x)
            for step in range(100):
                r = torch.acosh((-self.inner(value.unsqueeze(-2),x.unsqueeze(-3),
                                              keepdim=False)/k).clamp_min(1))
                coeff = torch.where(r < 1e-7, 1., r / torch.sinh(r))
                nxt = project((w*coeff) @ x)
                if (value-nxt).abs().max() < 2e-13:
                    value = nxt
                    break
                value = nxt
        return value.squeeze(-2) if reduce else value
''')
PY
