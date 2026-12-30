#!/bin/bash
set -eu
cd /workspace
python3 - <<'PY'
from pathlib import Path

def install(name, *bodies):
    path = Path(name)
    source = path.read_text()
    for body in bodies:
        source = source.replace('        raise NotImplementedError',body.strip('\n'),1)
    path.write_text(source)

install('network.py','''
        z0, z1 = self(start), self(finish)
        frac = th.linspace(0., 1., levels)[None, :, None]
        return th.lerp(z0[:, None], z1[:, None], frac)
''')
install('diffusion.py','''
        def predict(x, t, **kw):
            return model(x, t * 40, **kw)

        def times(x, i):
            return th.full((len(x),), i, dtype=th.long)

        x = start
        for i in range(self.num_timesteps - 1):
            x = self.ddim_reverse_sample(
                predict, x, times(x, i), model_kwargs={'z_mod': codes[:, 0]})['sample']
        x = x.repeat_interleave(codes.size(1), 0)
        z = codes.flatten(0, 1)
        for i in reversed(range(self.num_timesteps)):
            x = self.ddim_sample(predict, x, times(x, i), model_kwargs={'z_mod': z})['sample']
        return x.view(len(start), -1, start.size(1))
''','''
        # Predict the kinetic and capture processes from their priors.
        p = batch['prior']
        h = batch['initial']
        cells, modes = [], []
        for A,M in zip(batch['step'],batch['switch']):
            p = np.einsum('bcs,csd->bcd',p,A)
            h = h @ M
            cells.append(p.reshape(-1,3,11,2))
            modes.append(np.broadcast_to(h,(len(p),3)))
        return np.stack(cells,1),np.stack(modes,1)
''')
PY
