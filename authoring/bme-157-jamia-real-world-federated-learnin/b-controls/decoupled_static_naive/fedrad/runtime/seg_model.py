"""Deterministic 3D volumetric segmentation network and local/federated round trainer."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fedrad.runtime.ct_features import (
    extract_ct_features,
    resample_label_to_shape,
    resample_probs_to_shape,
)


NUM_CLASSES = 4  # 0: background, 1: Cons, 2: GGO, 3: PE


class FedRad3DSegNet(nn.Module):
    """Lightweight deterministic 3D volumetric segmentation network with decoupled per-class heads
    and a 3D neighborhood mean-field spatial refinement layer.
    """

    def __init__(self, c_in: int = 7, hidden: int = 14, n_classes: int = NUM_CLASSES):
        super().__init__()
        self.c_in = int(c_in)
        self.hidden = int(hidden)
        self.n_classes = int(n_classes)
        self.shared_proj = nn.Linear(self.c_in, self.hidden)
        self.shared_norm = nn.LayerNorm(self.hidden)
        self.class_heads = nn.ModuleList([nn.Linear(self.hidden, 1) for _ in range(self.n_classes)])
        self.direct_heads = nn.ModuleList([nn.Linear(self.c_in, 1) for _ in range(self.n_classes)])
        self.spatial_refine = nn.Linear(self.n_classes, self.n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, D, H, W)
        B, C, D, H, W = x.shape
        xf = x.permute(0, 2, 3, 4, 1).reshape(-1, C)
        h = F.silu(self.shared_norm(self.shared_proj(xf)))
        raw_f = torch.cat([ch(h) + dh(xf) for ch, dh in zip(self.class_heads, self.direct_heads)], dim=-1)
        raw = raw_f.reshape(B, D, H, W, self.n_classes).permute(0, 4, 1, 2, 3).contiguous()
        nbr = F.avg_pool3d(raw, kernel_size=3, stride=1, padding=1)
        nbr_f = nbr.permute(0, 2, 3, 4, 1).reshape(-1, self.n_classes)
        ref = self.spatial_refine(nbr_f).reshape(B, D, H, W, self.n_classes).permute(0, 4, 1, 2, 3).contiguous()
        return raw + 0.35 * ref


def build_model_from_meta(meta: Optional[Dict[str, Any]] = None) -> FedRad3DSegNet:
    meta = meta or {}
    return FedRad3DSegNet(
        c_in=int(meta.get("c_in", 7)),
        hidden=int(meta.get("hidden", 14)),
        n_classes=int(meta.get("n_classes", NUM_CLASSES)),
    )


def prepare_site_cases(
    cases: List[Dict[str, Any]],
    global_fp: Dict[str, Any],
    site_name: str = "site",
) -> List[Dict[str, Any]]:
    """Precompute 3D physical feature tensors and resampled training masks for a site's cohort."""
    prepared = []
    for case in cases:
        feats, orig_shape = extract_ct_features(case["hu"], case["spacing"], global_fp)
        obs_r = resample_label_to_shape(case["obs"], feats.shape[1:]) if "obs" in case else None
        prepared.append(
            {
                "case_id": case["case_id"],
                "features": feats,
                "obs": obs_r,
                "orig_shape": orig_shape,
                "spacing": tuple(float(s) for s in case["spacing"]),
            }
        )
    return prepared


def init_site_model(
    global_fp: Dict[str, Any],
    site_name: str = "site",
    seed: int = 42,
) -> Dict[str, Any]:
    """Initialize a deterministic site checkpoint dictionary compatible with checkpoint_final.pth."""
    torch.manual_seed(int(seed))
    # Infer feature dimension from dummy call
    dummy = np.full((12, 16, 16), -750.0, dtype=np.float32)
    f_dummy, _ = extract_ct_features(dummy, (1.5, 1.25, 1.25), global_fp)
    c_in = int(f_dummy.shape[0])
    net = FedRad3DSegNet(c_in=c_in, hidden=14, n_classes=NUM_CLASSES)
    meta = {"c_in": c_in, "hidden": 14, "n_classes": NUM_CLASSES}
    return {
        "network_weights": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
        "model_meta": meta,
        "site_name": site_name,
    }


def _train_on_prepared(
    net: FedRad3DSegNet,
    prepared_cases: List[Dict[str, Any]],
    epochs: int = 5,
    lr: float = 3.0e-2,
) -> float:
    """Starter basic cross-entropy training over prepared site cases."""
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    net.train()
    last_loss = 0.0
    for _ in range(int(epochs)):
        opt.zero_grad()
        total_loss = 0.0
        for item in prepared_cases:
            x = torch.from_numpy(item["features"][None])
            y = torch.from_numpy(item["obs"][None])
            logits = net(x)
            total_loss = total_loss + F.cross_entropy(logits, y)
        loss = total_loss / max(len(prepared_cases), 1)
        loss.backward()
        opt.step()
        last_loss = float(loss.detach().item())
    return last_loss


def local_train_round(
    checkpoint: Dict[str, Any],
    prepared_cases: List[Dict[str, Any]],
    global_fp: Dict[str, Any],
    site_name: str,
    federated_round: int,
    epochs_per_round: int = 5,
    seed: int = 42,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run one federated client round of deterministic local training and return updated checkpoint."""
    torch.manual_seed(int(seed))
    meta = checkpoint.get("model_meta") or {"c_in": int(prepared_cases[0]["features"].shape[0]), "hidden": 14, "n_classes": NUM_CLASSES}
    net = build_model_from_meta(meta)
    net.load_state_dict(checkpoint["network_weights"])
    loss_val = _train_on_prepared(net, prepared_cases, epochs=epochs_per_round, lr=3.0e-2)

    out_ckpt = {
        "network_weights": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
        "model_meta": meta,
        "site_name": site_name,
    }
    metrics = {"loss/train": loss_val, "epoch": int(federated_round), "fold": 0}
    return out_ckpt, metrics


def train_local_model(
    cases: List[Dict[str, Any]],
    global_fp: Dict[str, Any],
    site_name: str,
    total_epochs: int = 18,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train a standalone local model L_i on a single site's private training split."""
    torch.manual_seed(int(seed))
    prepared = prepare_site_cases(cases, global_fp, site_name=site_name)
    ckpt = init_site_model(global_fp, site_name=site_name, seed=seed)
    net = build_model_from_meta(ckpt["model_meta"])
    net.load_state_dict(ckpt["network_weights"])
    _train_on_prepared(net, prepared, epochs=total_epochs, lr=3.5e-2)
    ckpt["network_weights"] = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    return ckpt


def predict_from_features(
    checkpoint: Dict[str, Any],
    feats: np.ndarray,
    orig_shape: Sequence[int],
) -> np.ndarray:
    """Run deterministic inference from precomputed 3D feature tensor (C, D', H', W')."""
    meta = checkpoint.get("model_meta") or {"c_in": int(feats.shape[0]), "hidden": 14, "n_classes": NUM_CLASSES}
    net = build_model_from_meta(meta)
    net.load_state_dict(checkpoint["network_weights"])
    net.eval()
    with torch.no_grad():
        x = torch.from_numpy(feats[None])
        logits = net(x)[0]
        probs = F.softmax(logits, dim=0).cpu().numpy()
    return resample_probs_to_shape(probs, orig_shape)


def predict_volume_probs(
    checkpoint: Dict[str, Any],
    hu: np.ndarray,
    spacing: Sequence[float],
    global_fp: Dict[str, Any],
) -> np.ndarray:
    """Run deterministic inference on a single 3D CT scan and return (4, D, H, W) native-grid probabilities."""
    feats, orig_shape = extract_ct_features(hu, spacing, global_fp)
    return predict_from_features(checkpoint, feats, orig_shape)
