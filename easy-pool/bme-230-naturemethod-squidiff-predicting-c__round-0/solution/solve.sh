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
        # Keep the joint distribution but factor the transition along its axes.
        n, frames, _ = batch['y'].shape
        cell = np.empty((n, frames, 3, 11, 2))
        capture = np.empty((n, frames, 3))
        for lo in range(0, n, 16):
            sl = slice(lo, lo + 16)
            deck = profiles[sl]
            b = len(deck)
            power = np.expm1(deck)
            emissions = []
            for t in range(frames):
                genes = batch['panel'][t]
                x = power[..., genes]
                obs = batch['y'][sl, t]
                weights = batch['mix'][t]
                ll = np.zeros((b, 11, 11, 11, 3))
                for g in range(len(genes)):
                    a, c, d = x[..., g].transpose(1, 0, 2)
                    mu = (a[:, :, None, None, None] * weights[:, 0]
                          + c[:, None, :, None, None] * weights[:, 1]
                          + d[:, None, None, :, None] * weights[:, 2])
                    mu *= batch['gain'][t, g]
                    mu += batch['background'][t, g]
                    ll += np.log(mu) * obs[:, g, None, None, None, None] - mu
                rel = ll - ll.max((1, 2, 3, 4), keepdims=True)
                emissions.append(np.exp(np.maximum(-165,rel)).astype('d').reshape(b,11,1,11,1,11,1,3))

            def propagate(p, t, backward=False):
                # A cyclic permutation places the next contracted axis last.
                for mat in [batch['switch'][t]] + list(batch['step'][t, ::-1]):
                    m = mat.astype('d')
                    q = p.reshape(-1, len(m)) @ (m.T if backward else m)
                    p = q.reshape(p.shape)
                    p = np.ascontiguousarray(np.moveaxis(p, -1, 1))
                return p

            def normalize(p):
                return p / p.sum((1,2,3,4), keepdims=True)

            def weight(p, t):
                return (p.reshape(emissions[t].shape[0],11,2,11,2,11,2,3)
                        * emissions[t]).reshape(p.shape)

            init = batch['prior'][sl].astype('d')
            p = (init[:,0,:,None,None,None] * init[:,1,None,:,None,None]
                 * init[:,2,None,None,:,None] * batch['initial'].astype('d'))
            history = []
            for t in range(frames):
                p = normalize(weight(propagate(p, t), t))
                history.append(p)
            future = np.ones_like(p)
            for t in reversed(range(frames)):
                post = normalize(history[t] * future)
                for j in range(3):
                    cell[sl,t,j] = post.sum(tuple(i for i in (1,2,3,4) if i != j+1),
                                            dtype=float).reshape(b,11,2)
                capture[sl,t] = post.sum((1,2,3), dtype=float)
                if t:
                    future = normalize(propagate(weight(future, t), t, True))
        cell /= cell.sum((-2,-1), keepdims=True)
        capture /= capture.sum(-1, keepdims=True)
        return cell, capture
''')
PY
