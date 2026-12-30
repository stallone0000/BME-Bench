"""Regional population coupling port."""
import numpy as np
from column import advance


def project(source, weights):
    """Total arriving excitation in Hz. Last two axes are target, source."""
    return np.sum(source * weights, axis=-1)


def replay(batch, theta):
    """Run the connected protocol with the inferred column parameters."""
    raise NotImplementedError
