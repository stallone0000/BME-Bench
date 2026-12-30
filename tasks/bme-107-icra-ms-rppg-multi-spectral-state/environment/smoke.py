"""One interface check with a flat field. No accuracy test."""
import numpy as np
import loader
import reader


def fixture():
    flat = np.full((16,16,4), .5)
    y, x = np.indices(flat.shape[:2])
    modes = np.zeros((16,16,4,4))
    modes[..., :3, 0] = 1
    modes[..., :3, 1] = x[..., None] / 16
    modes[..., 3, 2] = 1
    modes[..., 3, 3] = y / 16
    movie = np.broadcast_to(flat, (160,16,16,4)).copy()
    return dict(flat=flat, video=movie, sigma=np.ones_like(movie),
                zone=(x >= 8).astype(int) + 2*(y >= 8),
                modes=modes, shutter=np.stack([np.eye(160)]*2),
                sensitivity=np.ones_like(flat)*[1,4,2,.9])


if __name__ == '__main__':
    s = fixture()
    net = reader.calibrated()
    p = loader.restore(s)
    assert p.shape == (160,4) and np.isfinite(p).all()
    h = reader.response_of(net, s, p)
    r = net.rate(p, h)
    assert h.shape == (160,) and r.shape == (120,) and np.isfinite(r).all()
    print('Interface OK')
