from typing import Any
import numpy as np
import torch
from torch import nn


class TwoStageScalingModel(nn.Module):
    def __init__(self, shape, pressure):
        super().__init__()
        self.auto_eval_in_forward = True
        self.models = nn.ModuleDict(dict(stage1=shape, stage2=pressure))

    def _extract_stage1_output(
        self,
        stage1_outputs: torch.Tensor | list | tuple,
        preserve_2d_features: bool = False,
    ) -> torch.Tensor:
        stage1_tensor = stage1_outputs
        if isinstance(stage1_tensor, (list, tuple)):
            stage1_tensor = stage1_tensor[0]
        if stage1_tensor is None:
            raise ValueError(
                f"{self.__class__.__name__} expected stage1 predictions, got None."
            )
        if stage1_tensor.dim() == 2 and (not preserve_2d_features):
            stage1_tensor = stage1_tensor.unsqueeze(1)
        return stage1_tensor

    def forward(self, batch_dict: dict[str, torch.Tensor]) -> dict[str, Any]:
        if self.auto_eval_in_forward:
            self.models["stage1"].eval()
        stage1_outputs = self.models["stage1"](batch_dict)
        stage1_predictions = stage1_outputs["predictions"]
        stage1_extras = stage1_outputs.get("extras", {})
        stage1_waveform_normalized = self._extract_stage1_output(stage1_predictions)
        stage2_batch = batch_dict.copy()
        stage2_batch["x"] = stage1_waveform_normalized
        if (
            stage1_waveform_normalized.dim() == 3
            and stage1_waveform_normalized.size(1) == 1
        ):
            b = stage1_waveform_normalized.size(0)
            if "src_idxs" in stage2_batch:
                stage2_batch["src_idxs"] = torch.zeros(
                    (b, stage2_batch["src_idxs"].size(1)),
                    dtype=stage2_batch["src_idxs"].dtype,
                    device=stage1_waveform_normalized.device,
                )
            if "src_mask" in stage2_batch:
                stage2_batch["src_mask"] = torch.ones_like(
                    stage2_batch["src_mask"], dtype=torch.bool
                )
        stage2_outputs = self.models["stage2"](stage2_batch)
        stage2_predictions = stage2_outputs["predictions"]
        if stage2_predictions.size(1) < 2:
            raise ValueError(
                f"TwoStageScalingModel requires stage2 predictions with at least two columns for SBP/DBP. Received shape: {stage2_predictions.shape}."
            )
        stage2_extras = stage2_outputs.get("extras", {})
        y_pred_sbp = stage2_predictions[:, 0:1]
        y_pred_dbp = stage2_predictions[:, 1:2]
        y_pred_waveform_unscaled = self._unscale_waveform(
            waveform_normalized=stage1_waveform_normalized,
            sbp=y_pred_sbp,
            dbp=y_pred_dbp,
        )
        return {
            "predictions": y_pred_waveform_unscaled,
            "extras": {
                "y_pred_sbp": y_pred_sbp,
                "y_pred_dbp": y_pred_dbp,
                "stage1_predictions": stage1_predictions,
                **stage1_extras,
                **stage2_extras,
            },
        }

    def _unscale_waveform(
        self, waveform_normalized: torch.Tensor, sbp: torch.Tensor, dbp: torch.Tensor
    ) -> torch.Tensor:
        sbp_e = torch.maximum(sbp.view(-1, 1, 1), dbp.view(-1, 1, 1))
        dbp_e = torch.minimum(sbp.view(-1, 1, 1), dbp.view(-1, 1, 1))
        waveform_unscaled = waveform_normalized * (sbp_e - dbp_e) + dbp_e
        return waveform_unscaled


class Refinement(nn.Module):
    # BEGIN EDIT
    def pressure(self, batch):
        a = batch["bank"][:, 1]
        p = torch.stack((a.amax(1), a.amin(1)), 1)
        return p.mean(0).repeat(len(batch["x"]), 1)

    # END EDIT

    def forward(self, batch):
        return dict(predictions=self.pressure(batch))
