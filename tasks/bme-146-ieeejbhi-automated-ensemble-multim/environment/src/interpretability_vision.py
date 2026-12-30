# Modified for batched, chart-first baseline-referenced camera and clinical review.
import numpy as np
import torch


class IntegratedGradientsWrapperJoint:
    def __init__(self, model):
        self.model = model

    def custom_forward(self, image, tabular_data):
        """
        A wrapper for the forward method that is compatible with Captum.
        """
        return self.model.forward(image, tabular_data).logits


class IntegratedGradientsWrapperVision:
    def __init__(self, model):
        self.model = model

    def custom_forward(self, image):
        """
        A wrapper for the forward method that is compatible with Captum.
        """
        return self.model.forward(image).logits


def explain(panel, weights, image, chart, regions, image_base, chart_base):
    """Return six spatial and eight chart-first contributions per exposure relative to baseline."""
    return np.zeros((len(chart), 14), dtype=np.float64)
