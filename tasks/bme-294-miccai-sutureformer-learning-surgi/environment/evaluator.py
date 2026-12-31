"""Evaluation protocol for surgical trajectory prediction."""

from typing import Any, Dict, Tuple

import torch

from direction_map import DIRECTION_VECTORS
from guidance_extrapolation import generate_test_guidance
from model import Navigator

class Evaluator:
    """Evaluates trajectory prediction using greedy rollout and standard metrics."""

    def __init__(
        self,
        model: Navigator,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.model = model
        self.device = device

    def _rollout_batch(
        self, batch: Dict[str, Any], exchange=None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run softmax-weighted rollout on a single batch.

        Returns:
            pred_px: [B, max_pred, 2] predicted positions in pixel space.
            trace and guidance tensors.
        """
        obs_images = batch["obs_images"].to(self.device)
        obs_coords = batch["obs_coords"].to(self.device)
        obs_mask = batch["obs_mask"].to(self.device)
        n_pred = batch["n_pred"].to(self.device)
        n_obs = batch["n_obs"].to(self.device)

        B = obs_images.shape[0]
        max_pred = int(n_pred.max())

        # Encode observations
        z_ctx = self.model.encode_observation(obs_images, obs_coords, obs_mask)

        if hasattr(self.model, "condition_on_probe"):
            z_ctx = self.model.condition_on_probe(z_ctx, batch["probe"], batch["displacement"])

        if hasattr(self.model, "condition_on_wrist"):
            z_ctx = self.model.condition_on_wrist(z_ctx, batch["sweeps"], batch["encoder"])

        # Generate pseudo-guidance for testing
        guidance = generate_test_guidance(obs_coords, obs_mask, n_pred, obs_images, batch["demos"], z_ctx)

        if guidance.shape != (B, max_pred, 2) or guidance.dtype != torch.float32:
            raise ValueError("Expected float32 guidance [B,P,2]")

        if exchange:
            exchange.plan(guidance)
        # Start from last valid observed position
        last_obs_idx = (n_obs - 1).clamp(min=0)
        current_pos = obs_coords[torch.arange(B, device=self.device), last_obs_idx, :]

        predicted, trace = [], []
        for k in range(max_pred):
            active_mask = k < n_pred
            step_ratio = torch.zeros(B, 1, device=self.device)
            if active_mask.any():
                step_ratio[active_mask, 0] = k / n_pred[active_mask].float()

            guidance_pos = guidance[:, min(k, max_pred - 1), :]
            sample = exchange.read(B) if exchange else batch["live"][:, k].clone()
            if hasattr(self.model, "observe_load"):
                before, valid = sample.clone(), active_mask.clone()
                z_ctx = self.model.observe_load(z_ctx, sample, valid)
                if not torch.equal(sample, before) or not torch.equal(active_mask, valid):
                    raise ValueError("Load packet and activity mask are read-only")
            inputs = current_pos, guidance_pos, step_ratio
            saved = [x.clone() for x in inputs]
            direction_logits, magnitude = self.model.predict_step(
                z_ctx, current_pos, guidance_pos, step_ratio
            )

            if any(not torch.equal(x,y) for x,y in zip(inputs,saved)):
                raise ValueError("Policy inputs are read-only")
            if direction_logits.shape != (B, 9) or direction_logits.dtype != torch.float32:
                raise ValueError("Expected float32 logits [B,9]")
            if magnitude.shape != (B, 1) or magnitude.dtype != torch.float32:
                raise ValueError("Expected float32 magnitudes [B,1]")

            # Softmax-weighted displacement: probability-weighted average
            # over all direction vectors instead of argmax
            probs = torch.softmax(direction_logits, dim=-1)  # [B, 9]
            trace.append(torch.cat([direction_logits, magnitude], dim=1))
            dirs = DIRECTION_VECTORS.to(self.device)  # [9, 2]
            weighted_dir = (probs @ dirs)  # [B, 2]
            displacement = weighted_dir * magnitude  # [B, 2]
            next_pos = (current_pos + displacement).clamp(0.0, 1.0)

            # Only update active samples
            current_pos = torch.where(active_mask.unsqueeze(1), next_pos, current_pos)
            predicted.append(next_pos)
            if exchange:
                exchange.commit(next_pos * next_pos.new_tensor([1263, 901]), trace[-1])

        predicted = torch.stack(predicted, dim=1)  # [B, max_pred, 2]

        # Convert to pixel space for metric computation
        pred_px = predicted.clone()
        pred_px[:, :, 0] *= 1263
        pred_px[:, :, 1] *= 901
        return pred_px, torch.stack(trace, 1), guidance
