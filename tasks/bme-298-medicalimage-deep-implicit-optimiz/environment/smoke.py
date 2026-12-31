import numpy as np
import torch
from models.lku2d import FeatureBank
from solver.diffeo import register

if __name__ == '__main__':
    torch.manual_seed(0)
    torch.set_num_threads(2)
    y, x = np.mgrid[:96, :96]
    p = (x-47)**2 + (y-48)**2
    mask = (p > 15**2) & (p < 28**2)
    tags = np.stack([np.cos(x), np.sin(x), np.cos(y), np.sin(y)], -1)
    loc = np.argwhere(mask)[:, ::-1][::100]
    scan = dict(tags=np.stack([tags, tags]).astype('f'), mask=mask,
                pitch=np.full(2, 2*np.pi, 'f'), marks=np.tile(loc, (1, 2)).astype('f'))
    with torch.no_grad():
        feats = FeatureBank().eval()(scan)
    assert len(feats) == 2
    for f, n in zip(feats, (48, 96)):
        assert f.shape == (2, f.shape[1], n, n) and 2 <= f.shape[1] <= 8
        assert f.dtype == torch.float32 and f.isfinite().all() and f.abs().max() <= 128
    u = register(feats, scan['marks'])
    assert u.shape == (96, 96, 2) and np.isfinite(u).all()
    print('Interface OK')
