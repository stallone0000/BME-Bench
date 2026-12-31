import torch
import numpy as np
from spatial import SpatialLearner
from window import MaskedWindow, layout, select
from channels import predefined_channels

with torch.no_grad():
    torch.manual_seed(17)
    rng = np.random.default_rng(7)
    C, T = 30, 40
    i, r, _ = layout(predefined_channels[::2], 1)
    banks = [(rng.normal(size=(60, 4)), rng.normal(size=(24, 4))) for _ in range(4)]
    model = select(SpatialLearner(60, 24, 8, 8, T).double(), banks, i, r, 1)
    fields = model.adjoint(i, r)
    assert fields.shape == (C, 8) and fields.dtype == np.float64
    visible = rng.random((C, T//20)) > .5
    eeg = MaskedWindow().double()(torch.randn(1, C, T, dtype=torch.float64),
                                  torch.from_numpy(~visible.reshape(1, -1)))[0].numpy()
    dynamics = np.tile(np.array([1.65, -.87, .8])[:, None, None], (1, 8, T))
    for j in range(T//20):
        sl = slice(20*j, 20*j+20)
        model.front_end = (np.roll(np.arange(C), 1), np.full(C, .75),
                           np.full(C, .25), fields[:, :3], fields[:, 4:7], 5.0)
        modes = model.recover(eeg[:, sl].copy(), visible[:, j:j+1].copy(),
                              fields, dynamics[:, :, sl].copy(), np.ones(C))
        assert type(modes) is np.ndarray and modes.shape == (8, 20)
        assert modes.dtype == np.float64 and np.isfinite(modes).all()
    print("Interface OK")
