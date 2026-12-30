"""Shape check on one short, uncalibrated noise record."""
import numpy as np
import torch
from nets.decoder import CNNLSTMDecoder
from nets.ODE_solver import ECGParameterEstimator
from nets.readout import cycles, assemble

if __name__ == '__main__':
    torch.manual_seed(0)
    rng = np.random.default_rng(37)
    x = rng.normal(size=(50, 710))
    quiet = rng.normal(size=(50, 1600))
    kernel = rng.normal(size=(2, 2, 50, 65))
    with torch.no_grad():
        features = CNNLSTMDecoder().eval()(x, quiet, kernel, 4)
        beats = ECGParameterEstimator().eval()(features)
    assert isinstance(beats, np.ndarray) and beats.shape == (4, 3)
    assert beats.dtype == np.float64 and np.isfinite(beats).all()
    assert assemble(beats[:, 0], cycles(beats), 710)[0].shape == (710,)
    print('Interface OK')
