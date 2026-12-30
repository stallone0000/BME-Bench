"""Site-local respiratory phase interface. See CONTRACT.md for coordinates and limits."""
import numpy as np


def track_phase(reference, mask, spacing, measured, pairs, state):
    """Return the current-to-reference pull displacement in mm and restart state."""
    # Existing export assumes a breath hold.
    return np.zeros((3, *reference.shape), np.float32), b""
