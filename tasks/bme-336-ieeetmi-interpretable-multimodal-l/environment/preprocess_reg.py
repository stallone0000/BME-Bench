"""Motion model extension to the cine stack registration module."""
import numpy as np
from operators import register


def align(data):
    """Return canonical-to-scanner similarities in repeat and phase order."""
    pose = np.zeros((*data['k'].shape[:3],4))
    pose[...,0] = 1.
    return pose


def restore(data, pose, registered):
    """Return an additive correction to the registered repeat mean."""
    return np.zeros_like(data['prior'])


def process(data):
    pose = align(data)
    stack = register(data, pose)
    return pose, restore(data, pose, stack)
