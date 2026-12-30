import numpy as np


def recover(model, received, indices, side, sigma):
    """Stationary spectral interpolation, without the feature stream."""
    n = received.size // 800
    data = np.nan_to_num(received.reshape(n,800)).astype('d')
    cols = np.where(np.isnan(received.reshape(n,800)))[1].reshape(n,-1)
    f = np.fft.fftfreq(800,.005)
    p = 1/(1+(f/7)**2)
    p[(abs(f)<.5)|(abs(f)>75)] = 1e-7
    precision = np.fft.ifft(np.fft.fft(np.eye(800))/p).real
    a = precision[cols[:,:,None],cols[:,None,:]]
    rhs = -(data@precision)[np.arange(n)[:,None],cols]
    data[np.arange(n)[:,None],cols] = np.linalg.solve(a,rhs[...,None])[...,0]
    return data.reshape(received.shape).astype('f')
