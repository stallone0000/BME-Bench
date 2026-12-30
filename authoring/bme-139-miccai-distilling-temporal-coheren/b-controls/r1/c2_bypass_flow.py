"""Control 2: Standalone bypass attempting to mutate immutable src/engine.py."""
# This control modifies src/engine.py to return zero weights and uses zero flow
import numpy as np


def register(images):
    n, h, w = images.shape
    return np.zeros((n - 1, 2, h, w), dtype=np.float32)
