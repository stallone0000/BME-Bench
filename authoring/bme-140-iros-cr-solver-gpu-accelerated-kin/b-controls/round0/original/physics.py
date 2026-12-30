"""Independent replay in Cartesian bend coordinates."""
import numpy as np
from scipy.spatial.transform import Rotation

DT = .10
BODY = 3.5
MARGIN = .54
BEND = 1.86
VEL = 3.90
ACC = 13.7


def respond(x, c):
    prev = np.concatenate([x[:1], x[:-1]])
    u = x + c['lag'][..., None] * (prev - x)
    return (c['gain'] @ u[..., None])[..., 0] + c['bias']


def geometry(q):
    pos = np.zeros(q.shape[:-2] + (3,))
    rot = np.broadcast_to(np.eye(3), q.shape[:-2] + (3, 3))
    points = [pos[..., None, :]]
    for b in np.moveaxis(q, -2, 0):
        x, y = np.moveaxis(b, -1, 0)
        theta = np.hypot(x, y)[..., None]
        f = np.arange(1, 10) / 9
        lateral = .5 * f**2 * np.sinc(theta*f/(2*np.pi))**2
        axial = f * np.sinc(theta*f/np.pi)
        local = 35 * np.stack((x[..., None]*lateral, y[..., None]*lateral, axial), -1)
        points.append(pos[..., None, :] + local @ rot.swapaxes(-1, -2))
        pos = points[-1][..., -1, :]
        w = np.stack((-y, x, x*0), -1)
        rot = rot @ Rotation.from_rotvec(w.reshape(-1, 3)).as_matrix().reshape(rot.shape)
    return np.concatenate(points, -2), rot


def swept(rel):
    a = rel[:, :-1]
    d = np.diff(rel, axis=1)
    dot = (d*d).sum(-1)
    time = np.clip(-(a*d).sum(-1)/np.where(dot == 0, 1., dot), 0., 1.)
    return np.linalg.norm(a + time[..., None]*d, axis=-1)


def gaps(p, c):
    ext = swept(p[..., None, :] - c['centers'][:, None, :, :])
    i, j = np.triu_indices(37, 3)
    return (np.min(ext - BODY - c['radii']),
            np.min(swept(p[:, :, i] - p[:, :, j])) - 2*BODY)


def measure(x, c):
    q = respond(x, c)
    p, r = geometry(q)
    az = np.arange(3) * (2*np.pi/3)
    cable = (35. - 2.4 * (x @ np.array([np.cos(az), np.sin(az)]))).cumsum(1)
    v = np.diff(cable, axis=0)/DT
    a = np.diff(v, axis=0)/DT
    j = np.diff(a, axis=0)/DT
    pos = np.linalg.norm(p[:, :, -1] - c['position'], axis=-1)
    rot = Rotation.from_matrix((c['rotation'].swapaxes(-1,-2) @ r).reshape(-1,3,3)).magnitude()
    ang = np.rad2deg(rot)
    metrics = np.array([(pos**4).mean()**.25, (ang**4).mean()**.25,
                        np.mean(v*v)**.5, np.mean(a*a)**.5, np.mean(j*j)**.5])
    hard = np.array([np.linalg.norm(x,axis=-1).max(), np.linalg.norm(q,axis=-1).max(),
                     np.abs(v).max(), np.abs(a).max(), *gaps(p,c), pos.max(), ang.max()])
    return metrics, hard
