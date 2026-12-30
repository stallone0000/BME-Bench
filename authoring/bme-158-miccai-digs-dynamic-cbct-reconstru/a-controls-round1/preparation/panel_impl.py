"""Framewise panel correction and calibrated camera construction."""
import os
import tempfile

import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt


class PanelStream:
    def __init__(self, mix):
        self.mix = mix.astype(float)
        self.history = None
        phi = np.arange(8)*np.pi/8
        axes = np.stack((np.cos(phi), np.sin(phi)), 1)
        # Leave-one-out optical gauge consensus.
        self.keep = np.array([np.delete(np.arange(8), i) for i in range(8)])
        self.design = axes[self.keep]
        self.inverses = np.linalg.pinv(self.design)

    def step(self, projections, invalid, gauge, monitor, soft, scatter, retain):
        g = gauge[self.keep]
        candidates = (self.inverses @ g[...,None])
        err = (self.design @ candidates)[...,0] - g
        shift = candidates[np.argmin((err**2).sum(1)),:,0]
        read = np.exp(-projections.astype(float))
        if invalid.any():
            near = distance_transform_edt(invalid, return_distances=False, return_indices=True)
            read = read[tuple(near)]
        if self.history is None:
            self.history = np.zeros((2,*read.shape))
        r = retain.astype(float)[:,None,None]
        trail = (self.mix * retain) @ self.history.reshape(2,-1)
        flux = (read-trail.reshape(read.shape))/(1-self.mix@retain)
        self.history = r*self.history+(1-r)*flux
        mixed = flux/np.median(monitor)
        trans = mixed
        for _ in range(6):
            trans = mixed - scatter*gaussian_filter(1-trans, 2, radius=4, mode='mirror')
        trans = trans.clip(.004,1.)
        line = -np.log(trans)
        for _ in range(5):
            lo = soft*np.exp(-1.31*line)
            hi = (1-soft)*np.exp(-.79*line)
            line += (lo+hi-trans)/(1.31*lo+.79*hi)
        return line.clip(min=0).astype('f'), shift.astype('f')


def calibrated_scene(input_npz, output_dir):
    from cbct4d.dataset import Scene

    with np.load(input_npz, allow_pickle=False) as f:
        scan = dict(f)
    stream = PanelStream(scan['mix'])
    panels = zip(*(scan[key] for key in
                   ('projections','invalid','gauge','monitor','soft','scatter','retain')))
    lines, offsets = zip(*(stream.step(*args) for args in panels))
    lines, offsets = np.stack(lines), np.stack(offsets)
    np.savez(os.path.join(output_dir,'panel.npz'), mono=lines, shift=offsets)
    scan['offDetector'] = scan['offDetector'] + offsets.T
    scan['projections'] = lines
    with tempfile.NamedTemporaryFile(suffix='.npz') as tmp:
        np.savez(tmp, **scan)
        tmp.flush()
        return Scene(tmp.name, data_device='cuda', shuffle=False)
