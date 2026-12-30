"""One synthetic interface check. No performance estimate."""
import numpy as np
import torch
from instrument import Instrument


def main():
    torch.manual_seed(0)
    device = Instrument(800)
    t = np.arange(800)/200
    traces = np.sqrt(2)*np.sin(2*np.pi*9*t+np.arange(19)[:,None])
    x = traces.astype('f')[None].copy()
    raw = x.copy()
    rng = np.random.default_rng(0)
    for tile in raw.reshape(-1, 50):
        for cell in tile.reshape(5, 10):
            start = rng.integers(1, 6)
            cell[start:start+4] = np.nan
    indices = tuple(np.arange(k) for k in (36,40,32))
    from scipy.ndimage import convolve1d
    f = convolve1d(x.astype(float).reshape(-1,200),np.array([1,4,6,4,1])/16,axis=-1)
    f = f.reshape(19,4,200)
    shared = np.fft.rfft(f.mean(0))
    shared[:,:7] = shared[:,15:] = 0
    f -= .9*.68*np.tanh(np.fft.irfft(shared)/.8)
    z = device.patch_embed(torch.from_numpy((np.arcsinh(.55*f)/.55).reshape(x.shape).astype('f')))
    side = tuple(p.numpy()[...,ids].copy() for p,ids in zip(z,indices))
    sigma = tuple(np.where(ids<k,6e-6,.005) for ids,k in zip(indices,(4,8,12)))
    try:
        y = device.patch_embed.recover(raw.copy(),indices,side,sigma)
    except NotImplementedError:
        raise SystemExit("Backbone loaded. Receiver still missing.")
    assert isinstance(y,np.ndarray) and y.shape == x.shape and y.dtype == np.float32
    assert np.isfinite(y).all() and np.array_equal(y[np.isfinite(raw)],raw[np.isfinite(raw)])
    print("Receiver interface OK")


if __name__ == '__main__':
    main()
