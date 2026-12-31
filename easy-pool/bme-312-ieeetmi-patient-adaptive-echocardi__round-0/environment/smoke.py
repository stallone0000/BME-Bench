import numpy as np
from agent import Scanner

frame = np.linspace(0, 1, 96**2).reshape(96, 96)
scan = Scanner(frame, 12)
for i in range(2):
    m = scan.state.mask[..., -1].copy()
    y = frame * m
    out = scan.step(y)
    assert out.shape == frame.shape and np.isfinite(out).all()
    assert np.array_equal(out[m], y[m])
    assert scan.state.posterior_samples.shape == (4, 96, 96, 3)
print("Interface OK")
