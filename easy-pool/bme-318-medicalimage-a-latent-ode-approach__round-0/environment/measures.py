import math
import torch
import numpy as np

def second_difference(vertices_bvtc: torch.Tensor) -> torch.Tensor:
    """Finite-difference acceleration along time, shape [B,V,T-2,3]."""
    if vertices_bvtc.ndim != 4:
        raise ValueError(
            f"vertices_bvtc must have shape [B, V, T, C], got {tuple(vertices_bvtc.shape)}"
        )
    if vertices_bvtc.shape[2] < 3:
        return vertices_bvtc.new_zeros(
            vertices_bvtc.shape[0], vertices_bvtc.shape[1], 0, vertices_bvtc.shape[3]
        )
    return (
        vertices_bvtc[:, :, 2:, :]
        - 2.0 * vertices_bvtc[:, :, 1:-1, :]
        + vertices_bvtc[:, :, :-2, :]
    )


def reconstruction_metric_sums(
    pred_bvtc: torch.Tensor,
    target_bvtc: torch.Tensor,
    faces_f3: torch.Tensor,
) -> dict[str, float]:
    """Return additive sums/counts for reconstruction metrics."""
    if pred_bvtc.shape != target_bvtc.shape:
        raise ValueError(
            f"Prediction/target shape mismatch: {tuple(pred_bvtc.shape)} vs {tuple(target_bvtc.shape)}"
        )

    diff = pred_bvtc - target_bvtc
    per_vertex_l2 = torch.linalg.norm(diff, dim=-1)
    euclid_sum = float(per_vertex_l2.sum().item())
    euclid_count = int(per_vertex_l2.numel())

    faces = faces_f3.to(device=pred_bvtc.device, dtype=torch.long)
    pred_fn = torch.nn.functional.normalize(
        torch.cross(
            pred_bvtc[:, faces[:, 1], :, :] - pred_bvtc[:, faces[:, 0], :, :],
            pred_bvtc[:, faces[:, 2], :, :] - pred_bvtc[:, faces[:, 0], :, :],
            dim=-1,
        ),
        dim=-1,
        eps=1e-8,
    )
    target_fn = torch.nn.functional.normalize(
        torch.cross(
            target_bvtc[:, faces[:, 1], :, :] - target_bvtc[:, faces[:, 0], :, :],
            target_bvtc[:, faces[:, 2], :, :] - target_bvtc[:, faces[:, 0], :, :],
            dim=-1,
        ),
        dim=-1,
        eps=1e-8,
    )
    cos_sim = (pred_fn * target_fn).sum(dim=-1).clamp(-1.0, 1.0)
    ang_deg = torch.arccos(cos_sim) * (180.0 / math.pi)
    normal_sum = float(ang_deg.sum().item())
    normal_count = int(ang_deg.numel())

    pred_acc = second_difference(pred_bvtc)
    target_acc = second_difference(target_bvtc)
    acc_error = torch.linalg.norm(pred_acc - target_acc, dim=-1)
    accel_sum = float(acc_error.sum().item())
    accel_count = int(acc_error.numel())

    return {
        "euclid_sum": euclid_sum,
        "euclid_count": float(euclid_count),
        "normal_sum": normal_sum,
        "normal_count": float(normal_count),
        "accel_sum": accel_sum,
        "accel_count": float(accel_count),
    }


def _polyline_length_bvtc(
    vertices_bvtc: np.ndarray,
    path_indices: np.ndarray,
) -> np.ndarray:
    """Compute polyline lengths for one indexed path over batched frames."""
    path = np.asarray(path_indices, dtype=np.int64).reshape(-1)
    if path.size < 2:
        batch_size = int(vertices_bvtc.shape[0])
        num_frames = int(vertices_bvtc.shape[2])
        return np.full((batch_size, num_frames), np.nan, dtype=np.float32)

    points = vertices_bvtc[:, path, :, :]
    segments = points[:, 1:, :, :] - points[:, :-1, :, :]
    lengths = np.linalg.norm(segments, axis=-1).sum(axis=1)
    return np.asarray(lengths, dtype=np.float32)


