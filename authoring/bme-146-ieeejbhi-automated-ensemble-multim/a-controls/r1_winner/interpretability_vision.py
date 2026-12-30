# Modified for batched, simultaneous baseline-referenced camera and clinical review.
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
    """Return six spatial and eight chart contributions per exposure relative to baseline."""
    def array(value):
        return value.detach().numpy() if torch.is_tensor(value) else np.asarray(value)

    image_delta = array(image - image_base).reshape(len(chart), array(image_base).size)
    chart_delta = array(chart - chart_base)
    pixel_group = np.tile(array(regions).ravel(), 3)
    chart_group = [slice(0, 1), slice(1, 15)]
    chart_group.extend(slice(i, i + 2) for i in range(15, 27, 2))
    contrast = np.array([-1., 1., 1., -1., 1., -1.]) / 3
    total = np.zeros((len(chart), 14), dtype=np.float64)

    def head(model, weight, camera=None, camera_first=False):
        if weight == 0:
            return
        first, _, _, last = model
        linear = array(first.weight).T
        output = array(last.weight).T @ contrast * weight
        intercept = array(first.bias).copy()
        directions = np.zeros((len(chart), 14, len(output)))
        if camera is None:
            tabular = linear
            visual = None
        else:
            start, slope, grouped, knots = camera
            width = len(start)
            if camera_first:
                visual, tabular = linear[:width], linear[width:]
            else:
                tabular, visual = linear[:-width], linear[-width:]

        if len(tabular):
            intercept += array(chart_base) @ tabular
            for g, columns in enumerate(chart_group, 6):
                directions[:, g] = chart_delta[:, columns] @ tabular[columns]
            chart_slope = chart_delta @ tabular
        else:
            chart_slope = np.zeros((len(chart), len(output)))
        if visual is None:
            fraction = _positive_fraction(intercept, intercept + chart_slope)
            total[:] += np.einsum("ngh,nh,h->ng", directions, fraction, output)
            return

        values = start + knots[..., None] * slope[:, None, :]
        preactivation = (
            np.maximum(values, 0) @ visual + intercept
            + knots[..., None] * chart_slope[:, None, :]
        )
        midpoint = (knots[:, :-1] + knots[:, 1:]) * 0.5
        camera_active = start + midpoint[..., None] * slope[:, None, :] > 0
        head_duration = np.diff(knots, axis=1)[..., None] * _positive_fraction(
            preactivation[:, :-1], preactivation[:, 1:]
        )
        head_integral = head_duration.sum(axis=1) * output
        total[:, 6:] += np.einsum("ngh,nh->ng", directions[:, 6:], head_integral)
        joint_integral = np.swapaxes(camera_active, 1, 2) @ head_duration
        camera_integral = (joint_integral * visual) @ output
        total[:, :6] += np.einsum("ngf,nf->ng", grouped, camera_integral)

    def camera_path(model):
        filters = array(model.filters).T
        start = array(image_base).ravel() @ filters + array(model.offsets)
        grouped = np.stack([
            image_delta[:, pixel_group == g] @ filters[pixel_group == g]
            for g in range(6)
        ], axis=1)
        slope = image_delta @ filters
        roots = np.divide(-start, slope, out=np.zeros_like(slope), where=slope != 0)
        knots = np.pad(np.clip(roots, 0, 1), ((0, 0), (1, 1)), constant_values=1)
        knots[:, 0] = 0
        knots.sort(axis=1)
        return start, slope, grouped, knots

    fixed = camera_path(panel.fixed)
    adapted = camera_path(panel.joint.imaging_model)
    head(panel.chart.model, weights[0] + 0.5 * weights[4])
    head(panel.photo.model, weights[1] + 0.5 * weights[4], fixed)
    head(panel.early.model, weights[2], fixed)
    head(panel.joint.classifier, weights[3], adapted, camera_first=True)
    return total


def _positive_fraction(left, right):
    """Fraction of a linear segment where its value is strictly positive."""
    positive = np.maximum(left, right)
    negative = np.minimum(left, right)
    fraction = (positive > 0).astype(np.float64)
    crossing = (negative < 0) & (positive > 0)
    np.divide(positive, positive - negative, out=fraction, where=crossing)
    return fraction
