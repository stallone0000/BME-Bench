import torch
import torch.nn.functional as F


def _ssim_loss(
    prediction: torch.Tensor, target: torch.Tensor, data_range: torch.Tensor
) -> torch.Tensor:
    dimensions = prediction.ndim - 2
    width = min(7, *prediction.shape[2:])
    if width < 2:
        raise ValueError(
            "Training volumes must contain at least two voxels per spatial dimension."
        )
    pool = F.avg_pool3d if dimensions == 3 else F.avg_pool2d
    mean_prediction, mean_target = (
        pool(prediction, width, stride=1),
        pool(target, width, stride=1),
    )
    correction = width**2 / (width**2 - 1)
    variance_prediction = correction * (
        pool(prediction.square(), width, stride=1) - mean_prediction.square()
    )
    variance_target = correction * (
        pool(target.square(), width, stride=1) - mean_target.square()
    )
    covariance = correction * (
        pool(prediction * target, width, stride=1) - mean_prediction * mean_target
    )
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mean_term = (2 * mean_prediction * mean_target + c1) / (
        mean_prediction.square() + mean_target.square() + c1
    )
    contrast_term = (2 * covariance + c2) / (
        variance_prediction.clamp_min(0) + variance_target.clamp_min(0) + c2
    )
    return 1 - (mean_term * contrast_term).mean()
