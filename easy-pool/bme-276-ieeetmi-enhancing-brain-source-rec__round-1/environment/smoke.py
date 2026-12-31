import numpy as np
import torch
from EEG_forward_model import EEGforward

rng = np.random.default_rng(10)
ijk = np.indices((4, 4, 4)).reshape(3, -1).T + 4
fields = rng.normal(size=(2, 50, 64, 3)) * 40
model = EEGforward(fields, 14. * ijk, ijk)
with torch.no_grad():
    out = model(torch.from_numpy(rng.normal(size=(5, 50))), np.full((5, 50), .1))
    assert out.shape == (5, 64, 3) and torch.isfinite(out).all()
    print("interface OK")
