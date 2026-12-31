"""Compact patch-pair encoding for the trajectory mixer."""
import numpy as np


def encode(iteration, level, link, patches_input):
    # One token per target time and material point.
    return patches_input[:, :, 4, 4, 4, 4, None].copy()
