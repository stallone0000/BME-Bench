import numpy as np
from scipy import signal


def estimate(wrist,witness,noise):
    y = wrist.copy()
    for row in y:
        bad = np.isnan(row[:,0])
        for col in row.T:
            col[bad] = np.interp(np.flatnonzero(bad),np.flatnonzero(~bad),col[~bad])
    for j,r in enumerate(witness):
        basis = np.column_stack([np.roll(r,k,axis=0) for k in range(3)]+[abs(r)*r])
        transfer = np.linalg.lstsq(np.diff(basis,axis=0),np.diff(y[j],axis=0),rcond=None)[0]
        y[j] -= basis@transfer
    return signal.savgol_filter(y,7,3,axis=1)


if __name__ == '__main__':
    t = np.arange(2400)/20
    x = np.stack((.08*np.sin(6*t), .02*np.cos(6*t), np.ones_like(t)), -1)[None]
    restored = estimate(x.copy(),np.zeros_like(x),.003)
    assert np.isfinite(restored).all()
