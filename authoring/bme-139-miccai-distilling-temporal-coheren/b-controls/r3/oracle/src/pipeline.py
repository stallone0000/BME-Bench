import numpy as np
from .utils.ultrasound_flow import register
from .train import repair


def calibrate(images, teacher, flipped, features):
    restored = np.flip(flipped, -1).copy()
    flow = register(images.copy())
    target = repair(images, teacher, restored, features, flow.copy())
    return flow, target
