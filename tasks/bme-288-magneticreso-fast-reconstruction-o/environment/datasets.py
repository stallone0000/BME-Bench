"""Spatial calibration for one slice. All arrays here use NumPy."""
import numpy as np


class Calibration:
    def __init__(self, scan):
        self.scan = scan
        self.img_cal = scan['reference'].reshape(len(scan['reference']), -1)
        self.grd = scan['xy'].reshape(-1, 2)
        self.src_vecs = scan['offsets']

    def pairs(self, shot, readout, voxel_inds, field):
        """Nominal voxel responses relative to one target, excluding electronic drift."""
        grd_batch = self.grd[voxel_inds]
        src_vecs_batch = self.src_vecs[readout, shot]
        target_batch = self.img_cal[:, voxel_inds].T
        db0_vals = field[shot].ravel()[voxel_inds]
        n = len(self.scan["xy"])
        h = np.clip(readout + np.arange(len(src_vecs_batch)) - 2, 0, n-1)
        times = self.scan["te"] + self.scan["dwell"][shot]*(h-n//2)
        source_phase = np.exp(2j*np.pi*db0_vals[:,None]*times)
        source_batch_temp = self.scan['moving'][shot].reshape(len(self.img_cal),-1)[:,voxel_inds].T
        exps = np.exp(-2j * np.pi * np.einsum('bd,jd->bj',grd_batch,src_vecs_batch))
        source_batch = np.einsum('bc,bj->bjc',source_batch_temp,exps*source_phase)
        return source_batch, target_batch

    def estimate(self):
        """Return field shifts in Hz [shot,y,x]."""
        raise NotImplementedError
