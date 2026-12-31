"""Acquisition metadata, geometric queries and fixed inference path."""
from dataclasses import dataclass
import numpy as np
import torch
from geometry import Geometry
from model import Model_mv


@dataclass
class Scan:
    ref: np.ndarray
    log: np.ndarray
    flux: np.ndarray
    angles: np.ndarray
    n: int
    spacing: float
    pitch: float
    dso: float
    dsd: float

    def coordinates(self, resolution=None):
        r = resolution or self.n
        p = np.indices((r,)*3).reshape(3, -1).T / (r-1)
        points = (p-.5)*(self.n-1)/self.n + .5
        d = self.ref.shape[-1]
        geo = Geometry(dict(nVoxel=[self.n], dVoxel=[self.spacing],
                            nDetector=[d-1], dDetector=[self.pitch],
                            DSO=self.dso, DSD=self.dsd))
        return np.stack([geo.project(points, a) for a in self.angles])


@torch.no_grad()
def embed(model, scan, views):
    n = scan.n
    data = dict(projs=torch.tensor(views.copy(), dtype=torch.float32)[None, :, None],
                points_lr_proj=torch.Tensor(scan.coordinates(n//2))[None],
                points_proj=torch.Tensor(scan.coordinates())[None],
                points_ct=torch.linspace(-1, 1, n),
                view_mask=None)
    data['points_ct'] = torch.cartesian_prod(*([data['points_ct']]*3))[None]
    return model.forward_points(model.encode(data), data).reshape((n,)*3).numpy().copy()


def check(x, shape, maximum):
    if (type(x) is not np.ndarray or x.dtype not in (np.float64, np.float32)
            or x.shape != shape or not np.isfinite(x).all()
            or float(x.min()) < 0 or float(x.max()) > maximum):
        raise ValueError('invalid field')
    return x.astype(float, copy=True)


def run(scan):
    model = Model_mv()
    views, state = model.encoder.calibrate(scan)
    views = check(views, scan.ref.shape, 2.)
    response = embed(model, scan, views)
    volume = model.point_decoder.reconstruct(scan, views.copy(), response, state)
    return views, check(volume, (scan.n,)*3, .03)
