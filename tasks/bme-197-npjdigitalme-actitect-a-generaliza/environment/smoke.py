import numpy as np
from wrist.pipeline import process, analyse, intensities

rng = np.random.default_rng(9)
poses = rng.normal(size=(80, 3))
poses /= np.linalg.norm(poses, axis=1)[:, None]
epochs = np.c_[poses, np.full_like(poses, .005), rng.uniform(25, 35, len(poses))]
time = np.arange(1200) / 100
xyz = np.zeros((len(time), 3))
xyz[:, 2] = 1
xyz[500:700, 0] = .25 * np.sin(20*time[500:700])
matrix, trace = process(epochs, time, xyz, time*0+30, time*0)
filtered, mask, bouts = analyse(trace)
features = intensities(filtered, bouts)
assert all(np.isfinite(x).all() for x in (matrix, trace, filtered, features))
print("Interface OK")
