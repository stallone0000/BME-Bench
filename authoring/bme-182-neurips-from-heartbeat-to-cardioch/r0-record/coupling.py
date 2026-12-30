import numpy as np
from ecg_mesh_model import Encoder
import phantom as p
from cases import generate
from score import scores

model = Encoder()
_, _, s, target, x = generate(model, np.random.default_rng(9), 1)
clean, lag, phases, xyz = target
def no_phase(dt):
    return dt[..., None].expand(-1, -1, -1, 16)*0.
model._fourier_features=no_phase
ablated = p.render(model, x, s)
print('Exact-state removal of timing features',scores(ablated, target)[0])
print('RMS projected change (mm)',np.sqrt(np.mean((p.tracks(x, phases, s)-p.tracks(x, ablated[2], s))**2)))
