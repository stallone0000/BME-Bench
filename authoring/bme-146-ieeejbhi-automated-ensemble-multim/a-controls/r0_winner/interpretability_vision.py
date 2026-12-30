# Modified for batched, simultaneous camera and clinical review.
import numpy as np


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


def _chart_directions(chart):
    directions = np.zeros((len(chart), 8, chart.shape[1]))
    directions[:, 0, 0] = chart[:, 0]
    directions[:, 1, 1:15] = chart[:, 1:15]
    for symptom in range(6):
        columns = slice(15 + 2 * symptom, 17 + 2 * symptom)
        directions[:, 2 + symptom, columns] = chart[:, columns]
    return directions


def _camera_path(camera, pixels, pixel_regions):
    filters = camera.filters.detach().numpy()
    offsets = camera.offsets.detach().numpy()
    slope = pixels @ filters.T
    directions = np.stack([
        pixels[:, pixel_regions == region] @ filters[:, pixel_regions == region].T
        for region in range(6)
    ], axis=1)

    # The camera mask is constant between its interior zero crossings.
    crossings = np.zeros_like(slope)
    np.divide(-offsets, slope, out=crossings, where=slope != 0)
    ends = np.zeros((len(slope), 2))
    ends[:, 1] = 1
    knots = np.sort(np.concatenate((ends, np.clip(crossings, 0, 1)), axis=1), axis=1)
    return offsets, slope, directions, knots


def _positive_duration(left, right, width):
    """Length of the positive portion of an affine segment."""
    rising = (left <= 0) & (right > 0)
    falling = (left > 0) & (right <= 0)
    fraction = ((left > 0) & (right > 0)).astype(np.float64)
    np.divide(right, right - left, out=fraction, where=rising)
    np.divide(left, left - right, out=fraction, where=falling)
    return width * fraction


def _head_contributions(head, evidence, chart, chart_directions,
                        camera_path=None, camera_first=False):
    first, _, _, last = head
    hidden_weights = first.weight.detach().numpy().T
    hidden_bias = first.bias.detach().numpy()
    # The final affine layer's bias has zero directional derivative.
    output_weights = last.weight.detach().numpy().T @ evidence

    if camera_path is None:
        chart_weights = hidden_weights
    else:
        offsets, camera_slope, region_directions, knots = camera_path
        width = camera_slope.shape[1]
        if camera_first:
            camera_weights, chart_weights = np.split(hidden_weights, [width])
        else:
            chart_weights, camera_weights = np.split(hidden_weights, [len(hidden_weights) - width])

    chart_slope = chart @ chart_weights
    if camera_path is None:
        duration = _positive_duration(hidden_bias, hidden_bias + chart_slope, 1)
        chart_result = (chart_directions @ chart_weights) @ (
            duration * output_weights)[..., None]
        return chart_result[..., 0]

    left, right = knots[:, :-1, None], knots[:, 1:, None]
    middle = left + (right - left) * 0.5
    active = offsets + middle * camera_slope[:, None, :] > 0
    # On each camera interval, every head preactivation is affine in t.
    intercept = (active * offsets) @ camera_weights + hidden_bias
    slope = (active * camera_slope[:, None, :]) @ camera_weights + chart_slope[:, None, :]
    duration = _positive_duration(intercept + left * slope,
                                  intercept + right * slope, right - left)
    hidden_integral = duration * output_weights
    chart_result = (chart_directions @ chart_weights) @ hidden_integral.sum(axis=1)[..., None]
    camera_integral = ((hidden_integral @ camera_weights.T) * active).sum(axis=1)
    region_result = region_directions @ camera_integral[..., None]
    return np.concatenate((region_result[..., 0], chart_result[..., 0]), axis=1)


def explain(panel, weights, image, chart, regions):
    """Integrate the signed group derivatives along the joint zero-baseline path."""
    pixels = image.detach().flatten(1).numpy()
    chart = chart.detach().numpy()
    pixel_regions = np.tile(regions.ravel(), image.shape[1])
    chart_directions = _chart_directions(chart)
    fixed_path = _camera_path(panel.fixed, pixels, pixel_regions)
    adapted_path = _camera_path(panel.joint.imaging_model, pixels, pixel_regions)
    contrast = np.array([-1, 1, 1, -1, 1, -1], dtype=np.float64) / 3
    # The late member averages the chart and photo logits for this contrast.
    chart_weight, photo_weight = weights[:2] + 0.5 * weights[4]

    result = np.zeros((len(chart), 14))
    result[:, 6:] = _head_contributions(
        panel.chart.model, chart_weight * contrast, chart, chart_directions)
    result[:, :6] += _head_contributions(
        panel.photo.model, photo_weight * contrast, chart[:, :0],
        chart_directions[:, :0, :0], fixed_path)
    result += _head_contributions(
        panel.early.model, weights[2] * contrast, chart, chart_directions, fixed_path)
    result += _head_contributions(
        panel.joint.classifier, weights[3] * contrast, chart, chart_directions,
        adapted_path, camera_first=True)
    return result
