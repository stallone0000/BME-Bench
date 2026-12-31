"""Wrong control 2: standalone-bypass guidance (ignores demos/observations)."""
import torch


def generate_test_guidance(obs_coords, obs_mask, n_pred, images, demos, context):
    B = obs_coords.shape[0]
    P = int(n_pred.max().item())
    return torch.full((B, P, 2), 0.5, dtype=torch.float32, device=obs_coords.device)
