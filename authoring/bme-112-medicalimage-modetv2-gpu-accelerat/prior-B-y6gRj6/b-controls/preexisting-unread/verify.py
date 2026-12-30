import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import map_coordinates

sys.path.insert(0, '/tests')
from phantoms import generate, CASES

ROOT = Path('/workspace')
NAMES = ('rms_mm','interface95_mm','log_volume','cycle_mm','bending')
POOLED = np.array([.555,.93,.104,.0182,.0302])
WORST = np.array([.84,1.37,.138,.0265,.0363])


def det(u):
    a,b,c = np.gradient(u[0])
    d,e,f = np.gradient(u[1])
    g,h,i = np.gradient(u[2])
    return (1+a)*((1+e)*(1+i)-f*h)-b*(d*(1+i)-f*g)+c*(d*h-(1+e)*g)


def measure(fields, spacing, truth, mask, edge):
    u = fields.astype('d')
    y = truth.astype('d')
    sp = np.array(spacing)[:,None,None,None]
    points = np.indices(u.shape[2:])
    error = np.linalg.norm((u-y)*sp, axis=1)
    logdiff, cycle, bending, bounds = [], [], [], []
    for flow, rev, target, valid in zip(u, u[::-1], y, mask):
        J = det(flow)
        assert det(target).min() > 0
        bounds.append(J.min())
        logdiff.extend(abs(np.log(J[valid].clip(1e-12))-np.log(det(target)[valid])))
        residual = flow + np.stack([map_coordinates(c, points+flow, order=1, mode='nearest')
                                    for c in rev])
        cycle.extend(((sp*residual)**2).sum(0)[valid])
        for j in range(3):
            bending.append(np.mean((np.diff(sp*flow,n=2,axis=j+1)/spacing[j]**2)**2))
    return [np.sqrt(np.mean(error[mask]**2)), np.percentile(error[edge],95),
            np.mean(logdiff), np.sqrt(np.mean(cycle)),np.sqrt(np.mean(bending))], min(bounds)


def main():
    start = time.monotonic()
    for name, digest in json.loads(Path('/tests/frozen.json').read_text()).items():
        path = ROOT / name
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'changed engine file {name}')
    sys.path.append(str(ROOT))
    from pyramid import register
    print(torch.cuda.get_device_name(), *NAMES, 'minJ', flush=True)
    values, jac = [], []
    fingerprint = hashlib.sha256()
    for i in range(len(CASES)):
        pair, spacing, truth, mask, edge = generate(i)
        torch.manual_seed(0)
        data = torch.from_numpy(pair).cuda()
        out = register(data, spacing, audit=True)
        assert out.is_cuda
        pred = out.detach().cpu().numpy()
        fingerprint.update(pred.tobytes())
        stats, j = measure(pred, spacing, truth, mask, edge)
        values.append(stats)
        jac.append(j)
        print(i, *['%.8f'%x for x in (*stats,j)], flush=True)
    worst, pooled = np.max(values,0), np.mean(values,0)
    for title, group, limits in [('pooled',pooled,POOLED), ('worst',worst,WORST)]:
        print(title, *['%.8f'%x for x in group], 'fail', np.array(NAMES)[group>limits])
    print('regimes over caps', (np.array(values)>WORST).sum(0).tolist())
    print('prediction sha256',fingerprint.hexdigest())
    peak = torch.cuda.max_memory_reserved()
    print('bytes GPU reserved', peak, 'allocated', torch.cuda.max_memory_allocated(),
          'cgroup peak',Path('/sys/fs/cgroup/memory.peak').read_text().strip(),
          'elapsed',round(time.monotonic()-start,2))
    return (np.all(worst<=WORST) and np.all(pooled<=POOLED) and
            min(jac)>0 and peak <= 2*1024**3)


if __name__ == '__main__':
    if main():
        Path('/logs/verifier/reward.txt').write_text('1.0\n')
