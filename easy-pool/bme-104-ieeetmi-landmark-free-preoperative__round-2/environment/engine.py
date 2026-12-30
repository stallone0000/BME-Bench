"""Frame adapter and fixed reconstruction operators."""
import numpy as np
import torch
from models import operators as op


def checked(value, shape, lo, hi):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all() or np.any(a < lo) or np.any(a > hi):
        raise ValueError(f"expected {shape}, finite values in [{lo},{hi}]")
    return a


def prepare(raw):
    d, k = map(torch.from_numpy, (raw['depth'], raw['K']))
    cloud = op.depth2pointcloud(d[None], k[None])[0].numpy()
    a, b = map(torch.from_numpy, (raw['src'], raw['dst']))
    conf = op.confidence(a[None], b[None], 0.065 / a.size(1))[0]
    return dict(raw, cloud=cloud, target=cloud[raw['sample']], confidence=conf.numpy())


def pose(f, coarse):
    s, idx, w = coarse
    m, n = len(f['sample']), len(f['V'])
    s = float(checked(s, (), .5, 2))
    idx = checked(idx, (m,), 0, n-1)
    w = checked(w, (m,), 0, 1)
    if (idx != idx.astype(int)).any() or w.sum() < 1 or np.unique(idx[w > 0]).size < 12:
        raise ValueError("invalid support")
    x = torch.from_numpy(f['V'][idx.astype(int)])
    y = torch.from_numpy(f['target'] * s)
    r, t, cond = op.SoftProcrustesLayer.batch_weighted_procrustes(
        x[None], y[None], torch.from_numpy(w.copy())[None,:,None], eps=0.)
    if not float(cond[0]) <= 1e5:
        raise ValueError("degenerate pose")
    return s, r[0].numpy(), t[0,:,0].numpy()


def reconstruct(f, initial, result):
    s, angle, dt, bulk, local = result
    s = float(checked(s, (), .5, 2))
    a = torch.from_numpy(checked(angle, (3,), -np.pi, np.pi).copy())
    dt = checked(dt, (3,), -120, 120)
    r = op.euler_to_SO3(a).numpy() @ initial[1]
    lag = .65 * f['memory']
    layers = []
    for name, coeff in [('bulk', bulk), ('local', local)]:
        b = torch.from_numpy(f[name])
        prior = lag[:6] if name == 'bulk' else lag[6:]
        c = torch.from_numpy(checked(coeff, (b.shape[2],), -4., 4.) + prior)
        gate = torch.from_numpy(f['gate'])[:,None] if name == 'local' else None
        layers.append(op.FlowLayer(b, c, gate))
    x, _ = op.Deformation_Pyramid(layers).warp(torch.from_numpy(f['V']))
    return s, r, x.numpy() @ r.T + (initial[2] + dt)


def estimate(raw):
    from models.matching import Matching
    from models.deform import Deformation
    f = prepare(raw)
    coarse = Matching()(f)
    s, r, t = init = pose(f, coarse)
    model = Deformation()
    model.load_pcds(f['V'] @ r.T + t, s * f['cloud'], torch.from_numpy(f['confidence']))
    result = model.register(f, init)
    reconstruct(f, init, result)
    return np.concatenate([np.asarray(v, dtype='<f8').ravel() for v in (*coarse, *result)])


def replay(raw, packed):
    f = prepare(raw)
    m, b, l = len(f['sample']), f['bulk'].shape[2], f['local'].shape[2]
    s0, idx, w, s, a, dt, bulk, local = np.split(packed, np.cumsum([1,m,m,1,3,3,b]))
    init = pose(f, (s0.item(), idx, w))
    return init, reconstruct(f, init, (s.item(), a, dt, bulk, local))


class Sequence:
    def __init__(self):
        self.memory = np.zeros(22)
        self.loads = []
        self.commands = []

    def frame(self, raw):
        if int(raw['epoch']) != len(self.loads):
            raise ValueError('out of order')
        return dict(raw, memory=self.memory.copy(),
                    past_load=np.array(self.loads).reshape(-1,2),
                    past_coeff=np.array(self.commands).reshape(-1,22))

    def commit(self, raw, packed):
        a = raw['retention']
        c = packed[-22:].copy()
        self.memory = a*self.memory + (1-a)*c
        self.commands.append(c)
        self.loads.append(raw['load'].copy())
