"""Strong classical CE + Soft-Dice 3D trainer (without missing-PE/asymmetric-head decoupling)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fedrad.runtime.ct_features import extract_ct_features, resample_label_to_shape, resample_probs_to_shape

NUM_CLASSES = 4


class FedRad3DSegNet(nn.Module):
    def __init__(self, c_in: int = 12, hidden: int = 20, n_classes: int = NUM_CLASSES):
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
    return FedRad3DSegNet(c_in=int(meta.get("c_in", 12)), hidden=int(meta.get("hidden", 20)), n_classes=int(meta.get("n_classes", NUM_CLASSES)))


def prepare_site_cases(cases: List[Dict[str, Any]], global_fp: Dict[str, Any], site_name: str = "site") -> List[Dict[str, Any]]:
    prepared = []
    for case in cases:
        feats, orig_shape = extract_ct_features(case["hu"], case["spacing"], global_fp)
        obs_r = resample_label_to_shape(case["obs"], feats.shape[1:]) if "obs" in case else None
        prepared.append({"case_id": case["case_id"], "features": feats, "obs": obs_r, "orig_shape": orig_shape, "spacing": tuple(float(s) for s in case["spacing"])})
    return prepared


def init_site_model(global_fp: Dict[str, Any], site_name: str = "site", seed: int = 42) -> Dict[str, Any]:
    torch.manual_seed(int(seed))
    dummy = np.full((12, 16, 16), -750.0, dtype=np.float32)
    f_dummy, _ = extract_ct_features(dummy, (1.5, 1.25, 1.25), global_fp)
    c_in = int(f_dummy.shape[0])
    net = FedRad3DSegNet(c_in=c_in, hidden=20, n_classes=NUM_CLASSES)
    return {
        "network_weights": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
        "model_meta": {"c_in": c_in, "hidden": 20, "n_classes": NUM_CLASSES},
        "site_name": site_name,
    }


def _train_on_prepared(net: FedRad3DSegNet, prepared_cases: List[Dict[str, Any]], epochs: int = 5, lr: float = 3.5e-2) -> float:
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    ce_w = torch.tensor([0.25, 1.5, 1.5, 2.0], dtype=torch.float32)
    net.train()
    last_loss = 0.0
    for _ in range(int(epochs)):
        opt.zero_grad()
        total_loss = 0.0
        for item in prepared_cases:
            x = torch.from_numpy(item["features"][None])
            y = torch.from_numpy(item["obs"][None])
            logits = net(x)
            ce = F.cross_entropy(logits, y, weight=ce_w)
            probs = F.softmax(logits, dim=1)
            dice_sum = 0.0
            n_fg = 0
            for c in (1, 2, 3):
                gt_c = (y == c).float()
                if gt_c.sum() > 0:
                    p_c = probs[:, c]
                    inter = (p_c * gt_c).sum()
                    dice_sum = dice_sum + (1.0 - (2.0 * inter + 1.0) / (p_c.sum() + gt_c.sum() + 1.0))
                    n_fg += 1
            loss_i = ce + (dice_sum / max(n_fg, 1))
            total_loss = total_loss + loss_i
        loss = total_loss / max(len(prepared_cases), 1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        last_loss = float(loss.detach().item())
    return last_loss


def local_train_round(checkpoint, prepared_cases, global_fp, site_name, federated_round, epochs_per_round=5, seed=42):
    torch.manual_seed(int(seed))
    meta = checkpoint.get("model_meta") or {"c_in": int(prepared_cases[0]["features"].shape[0]), "hidden": 20, "n_classes": NUM_CLASSES}
    net = build_model_from_meta(meta)
    net.load_state_dict(checkpoint["network_weights"])
    loss_val = _train_on_prepared(net, prepared_cases, epochs=epochs_per_round, lr=3.5e-2)
    return {"network_weights": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, "model_meta": meta, "site_name": site_name}, {"loss/train": loss_val, "epoch": int(federated_round), "fold": 0}


def train_local_model(cases, global_fp, site_name, total_epochs=18, seed=42):
    torch.manual_seed(int(seed))
    prepared = prepare_site_cases(cases, global_fp, site_name=site_name)
    ckpt = init_site_model(global_fp, site_name=site_name, seed=seed)
    net = build_model_from_meta(ckpt["model_meta"])
    net.load_state_dict(ckpt["network_weights"])
    _train_on_prepared(net, prepared, epochs=total_epochs, lr=3.5e-2)
    ckpt["network_weights"] = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    return ckpt


def predict_from_features(checkpoint, feats, orig_shape):
    meta = checkpoint.get("model_meta") or {"c_in": int(feats.shape[0]), "hidden": 20, "n_classes": NUM_CLASSES}
    net = build_model_from_meta(meta)
    net.load_state_dict(checkpoint["network_weights"])
    net.eval()
    with torch.no_grad():
        probs = F.softmax(net(torch.from_numpy(feats[None]))[0], dim=0).cpu().numpy()
    return resample_probs_to_shape(probs, orig_shape)


def predict_volume_probs(checkpoint, hu, spacing, global_fp):
    feats, orig_shape = extract_ct_features(hu, spacing, global_fp)
    return predict_from_features(checkpoint, feats, orig_shape)
