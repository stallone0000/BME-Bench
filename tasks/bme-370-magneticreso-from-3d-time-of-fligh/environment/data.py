import torch
from physics import broadcast_mask, ifft


def prepare(scan, measured):
    """Supply line confidence and calibration state for the dynamic cascades."""
    mask = broadcast_mask(scan["mask"])
    return mask.float(), None
