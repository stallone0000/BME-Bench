"""One interface check, no accuracy test."""
import numpy as np
import torch
from series import PulseSeries
from post_process import track

def check():
    t = np.arange(1200)/30
    x = np.tile(np.sin(2*np.pi*t), (8, 1))
    context = np.zeros((3,len(t)))
    wave = PulseSeries.recover(x,context)
    assert type(wave) is np.ndarray and wave.shape == (1200,) and wave.dtype == np.float64
    assert np.isfinite(wave).all()
    with torch.no_grad():
        z = PulseSeries(len(t))(torch.from_numpy(wave.copy())[None])[0].numpy()
    h = track(z)
    assert type(h) is np.ndarray and h.shape == (69,) and h.dtype == np.float64
    assert np.isfinite(h).all()
    print('Interface OK')

if __name__ == '__main__':
    check()
