"""One call on arbitrary noise, no accuracy fixture."""
import numpy as np
import torch
from nets.decoder import CNNLSTMDecoder
from nets.ODE_solver import ECGParameterEstimator

if __name__ == '__main__':
    rng = np.random.default_rng(37)
    with torch.no_grad():
        x = CNNLSTMDecoder().eval()(rng.normal(size=(50, 710)),
                                    rng.normal(size=(50, 1600)),
                                    rng.normal(size=(2, 2, 50, 65)), 4)
        y = ECGParameterEstimator().eval()(x)
    assert type(y) is np.ndarray and y.shape == (4, 3)
    assert y.dtype == np.float64 and np.isfinite(y).all()
    print('Interface OK')
