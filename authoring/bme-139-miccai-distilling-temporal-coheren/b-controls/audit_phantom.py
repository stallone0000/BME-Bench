"""B audit: truth-flow consistency and contract invariants for every hidden case."""
import sys
import numpy as np, torch
sys.path.insert(0, '/tests'); sys.path.insert(0, '/workspace')
from phantom import case, names
from src.utils.util import warp_image_with_flow

for i in range(4 * len(names)):
    cal, dep = case(i)
    out = []
    for sw in (cal, dep):
        img, t, r, f, z, fl = sw
        assert all(a.dtype == np.float32 for a in sw)
        w = warp_image_with_flow(torch.from_numpy(z[:-1, None]), torch.from_numpy(fl))[:, 0].numpy()
        inner = np.zeros(z.shape[1:], bool); inner[12:-12, 12:-12] = True
        band = (np.abs(z[1:]) <= 5) & inner
        err = np.abs(w - z[1:])[band]
        dy, dx = np.gradient(fl, axis=(2, 3))
        det = (1 - dx[:, 0]) * (1 - dy[:, 1]) - dy[:, 0] * dx[:, 1]
        fg = (z > 0).sum((1, 2))
        edge = np.concatenate([z[:, 0], z[:, -1], z[:, :, 0].reshape(len(z), -1), z[:, :, -1]], 1).max()
        out.append((err.mean(), err.max(), np.abs(fl).max(), det.min(), det.max(), fg.min(), edge,
                    img.min(), img.max(), np.abs(t - z).mean()))
    print(i, names[i // 4], ' | '.join(' '.join('%.3g' % v for v in o) for o in out), flush=True)
