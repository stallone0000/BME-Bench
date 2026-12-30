import numpy as np
from run import reconstruct

shape = (4, 4, 4, 8)
rng = np.random.default_rng(1)
packet = dict(
    shape=np.array(shape, dtype=np.int64),
    tokens=rng.normal(size=(3, 2, 32, 8)),
    shift=np.array([[0, 0, 0, 0], [1, 1, 1, 2], [0, 0, 0, 0]], dtype=np.int64),
    te=np.array([12.0, 30.0, 48.0]),
    tr=np.array(0.8),
    timing=np.zeros(4),
    t1=np.full(4, 1.5),
    flip=np.full((4, 8), 0.85),
    rf=np.ones((2, 8)) * 0.1,
    mix=np.full((3, 8), -1.0),
    delta=np.zeros((8, 3)),
    nav_drift=np.vstack([np.full(8, 0.2), np.linspace(0.0, 0.1, 8)]),
    nav_sd=np.full(3, 0.05),
    anat=rng.normal(size=shape[:3]) * 2.0,
    b0_basis=rng.normal(size=(2, *shape[:3])) * 0.02,
    b0_motion=np.zeros((2, 3)),
    b0_amp=np.full(2, 0.2),
    b0_tau=np.full(2, 2.0),
    pe_scale=np.array([1.0, -1.0, 1.0]),
    maps=rng.normal(size=(4, *shape[:3])) * 0.1,
    split=np.array(2, dtype=np.int64),
    design=rng.normal(size=(4, 8, 3)) * 0.2,
    tau=np.ones(4),
    amp=np.full(4, 0.5),
    coil=np.ones((1, 4, 4, 4)),
    drift=np.ones((1, 8)) * 0.1,
    sd=np.full(3, 0.2),
)
packet["tokens"][:, 0, 0] = np.nan
print("output shape", reconstruct(packet).shape)
