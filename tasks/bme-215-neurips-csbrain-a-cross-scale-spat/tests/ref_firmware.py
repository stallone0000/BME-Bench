"""Independent reference firmware and metric evaluator loaded from /opt/factory.py."""
from __future__ import annotations

import importlib.util
import math
from typing import Dict, List, Optional, Tuple

import torch

LABELS = "Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 Fz Cz Pz".split()
REGIONS = [0, 0, 0, 0, 4, 4, 1, 1, 3, 3, 0, 0, 2, 2, 2, 2, 0, 4, 1]
ORDER = [0, 10, 2, 16, 3, 11, 1, 6, 18, 7, 12, 14, 15, 13, 8, 9, 4, 17, 5]
INV_ORDER = [0] * len(ORDER)
for _pos, _acq in enumerate(ORDER):
    INV_ORDER[_acq] = _pos

LABEL_TO_IDX = {name: i for i, name in enumerate(LABELS)}
BIPOLAR_CHAINS = [
    ["Fp1", "F7", "T3", "T5", "O1"],
    ["Fp2", "F8", "T4", "T6", "O2"],
    ["Fp1", "F3", "C3", "P3", "O1"],
    ["Fp2", "F4", "C4", "P4", "O2"],
    ["Fz", "Cz", "Pz"],
]
BIPOLAR_EDGES: List[Tuple[int, int]] = [
    (LABEL_TO_IDX[chain[i]], LABEL_TO_IDX[chain[i + 1]])
    for chain in BIPOLAR_CHAINS
    for i in range(len(chain) - 1)
]


def load_factory_module(path: str = "/opt/factory.py"):
    spec = importlib.util.spec_from_file_location("_factory_recorder", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load factory module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ReferenceFirmware:
    """Exact contract-conforming firmware backed by untouched factory weights."""

    def __init__(self, factory_path: str = "/opt/factory.py"):
        self.factory_mod = load_factory_module(factory_path)
        self.model = self.factory_mod.calibrated()
        self.model.eval()
        self.model.requires_grad_(False)

    @staticmethod
    def _tem_bank(tem_layer, x: torch.Tensor) -> torch.Tensor:
        batch, chans, patches, feat = x.shape
        # Patch axis is spatial H, feature axis is input planes C
        h = x.permute(0, 1, 3, 2).contiguous().view(batch * chans, feat, patches, 1)
        fmaps = [conv(h) for conv in tem_layer.convs]
        cat = torch.cat(fmaps, dim=1)
        return cat.squeeze(-1).view(batch, chans, -1, patches).permute(0, 1, 3, 2).contiguous()

    @staticmethod
    def _inter_window_attn(layer, x: torch.Tensor) -> torch.Tensor:
        batch, chans, patches, feat = x.shape
        out = torch.empty_like(x)
        stride = min(patches, 5)
        for rem in range(stride):
            idx = list(range(rem, patches, 5))
            xr = x[:, :, idx, :].reshape(batch * chans, len(idx), feat)
            yr = layer.inter_window_attn(xr, xr, xr, need_weights=False)[0]
            out[:, :, idx, :] = yr.reshape(batch, chans, len(idx), feat)
        return layer.dropout2(out)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x_int = x[:, ORDER, :, :]
        mask_int = None if mask is None else mask[:, ORDER, :]
        h = self.model.patch_embedding(x_int, mask_int)
        for layer in self.model.encoder.layers:
            h = self._tem_bank(self.model.TemEmbedEEGLayer, h) + h
            h = self.model.BrainEmbedEEGLayer(h, self.model.area_config) + h
            h = h + self._inter_window_attn(layer, layer.norm1(h))
            h = h + layer._inter_region_attention_static(layer.norm2(h))
            h = h + layer._ff_block(layer.norm3(h))
        out_int = self.model.proj_out(h)
        return out_int[:, INV_ORDER, :, :]

    def probe_output_and_grad(
        self, x: torch.Tensor, probe: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x_req = x.detach().clone().to(dtype=torch.float32).requires_grad_(True)
        with torch.enable_grad():
            y = self.forward(x_req, mask=mask)
            scalar = (y * probe).sum()
            (grad_x,) = torch.autograd.grad(scalar, x_req)
        return y.detach(), grad_x.detach()

    def evaluate_recovery_metrics(
        self,
        restored: torch.Tensor,
        complete: torch.Tensor,
        lost: torch.Tensor,
        intact_backup: torch.Tensor,
    ) -> Dict[str, float]:
        est64 = restored.detach().to(torch.float64)
        cln64 = complete.detach().to(torch.float64)

        # W: normalized RMS error on lost patches
        est_lost = est64[lost]
        cln_lost = cln64[lost]
        w_val = ((est_lost - cln_lost).pow(2).sum() / cln_lost.pow(2).sum()).item()

        # D: relative RMS of consecutive differences (199 pairs) within lost patches
        de = est_lost[:, 1:] - est_lost[:, :-1]
        dt = cln_lost[:, 1:] - cln_lost[:, :-1]
        d_val = math.sqrt(((de - dt).pow(2).sum() / dt.pow(2).sum()).item())

        # S: normalized RMS error of unnormalized 200-pt rFFT magnitudes for bins 8..30 inclusive
        se = torch.fft.rfft(est_lost, dim=-1)[:, 8:31].abs()
        st = torch.fft.rfft(cln_lost, dim=-1)[:, 8:31].abs()
        s_val = ((se - st).pow(2).sum() / st.pow(2).sum()).item()

        # B: normalized RMS error of longitudinal bipolar differences where either endpoint lost
        num_b = 0.0
        den_b = 0.0
        for u, v in BIPOLAR_EDGES:
            sel = lost[0, u] | lost[0, v]
            if sel.any():
                be = est64[0, u, sel] - est64[0, v, sel]
                bt = cln64[0, u, sel] - cln64[0, v, sel]
                num_b += (be - bt).pow(2).sum().item()
                den_b += bt.pow(2).sum().item()
        b_val = num_b / den_b

        # Z: relative RMS of intact 16-dim firmware backup (firmware in float32, error in float64)
        with torch.no_grad():
            pred_z = self.forward(restored.detach().to(torch.float32))[..., :16].to(torch.float64)
        ref_z = intact_backup.detach().to(torch.float64)
        z_val = math.sqrt(((pred_z - ref_z).pow(2).sum() / ref_z.pow(2).sum()).item())

        visible = cln64[~lost]
        v = ((est64[~lost] - visible).norm() / visible.norm()).item()
        return dict(W=math.sqrt(w_val), V=v, D=d_val, S=math.sqrt(s_val), B=math.sqrt(b_val), Z=z_val)
