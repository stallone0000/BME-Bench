import numpy as np
from pipeline import Loop, Frame

volume = np.zeros((5, 224, 160), dtype=np.uint8)
volume[:, 82, :] = 2
volume[:, 144, :] = 3
x = np.arange(8, 51)
volume[2, np.rint(68 + (x - 50) * 8 / 6).astype(int), x] = 1
try:
    out = Loop(.4, 300.).step(volume, Frame(0, 0., 0., .4, 300.))
except NotImplementedError:
    raise SystemExit("Starter hooks incomplete")
assert np.isfinite(out).all() and out[2] < out[3] and 0 <= out[4] <= 300
print("Interface OK", out)
