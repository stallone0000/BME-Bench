import numpy as np
import torch
from .utils.util import warp_image_with_flow, warp_feature_with_flow


def repair(images, teacher, restored, features, flow):
    """Return corrected soft supervision for the calibration sequence."""
    return torch.sigmoid(torch.from_numpy(restored)).numpy()
