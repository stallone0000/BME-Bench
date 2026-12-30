"""Fixed calibration and deployment code."""
import torch
import torch.nn.functional as F
from .utils.util import warp_image_with_flow, warp_feature_with_flow
from .utils.losses import BCEDiceLoss


def knowledge_distillation_loss(student_logits, teacher_logits, temperature=4.0):
    student_probs = torch.sigmoid(student_logits / temperature)
    teacher_probs = torch.sigmoid(teacher_logits / temperature)
    kd_loss = torch.nn.functional.mse_loss(student_probs, teacher_probs)
    return kd_loss * (temperature ** 2)


def masked_avg_pool(feat, mask, eps=1e-6):
    masked = feat * mask
    denom = mask.sum(dim=[2, 3], keepdim=True).clamp(min=eps)
    pooled = masked.sum(dim=[2, 3], keepdim=True) / denom
    return pooled.squeeze(-1).squeeze(-1)


def get_adaptive_threshold(mask_probs, percentile=0.7):
    B = mask_probs.shape[0]
    thresholds = []
    for b in range(B):
        sorted_probs = torch.sort(mask_probs[b].flatten())[0]
        idx = int(len(sorted_probs) * percentile)
        thresholds.append(sorted_probs[idx])
    return torch.stack(thresholds)[:, None, None, None]


def pair_losses(sequence_probs, images, local, glob, flow):
    prev_img, curr_img = images[:-1], images[1:]
    prev_mask, curr_mask = sequence_probs[:-1], sequence_probs[1:]
    warp_prev_img = warp_image_with_flow(prev_img, flow)
    warp_prev_mask = warp_image_with_flow(prev_mask, flow)
    img_diff = torch.abs(torch.sum(curr_img - warp_prev_img, dim=1, keepdim=True))
    noc_mask = torch.exp(-1.0 * img_diff)
    mask_diff = torch.abs(curr_mask - warp_prev_mask)
    temporal_loss = 1.0 - torch.mean(noc_mask * (1.0 - mask_diff))

    prev_local_feat, curr_local_feat = local[:-1], local[1:]
    prev_global_feat, curr_global_feat = glob[:-1], glob[1:]
    thr = get_adaptive_threshold(curr_mask.detach())
    prev_fg = (prev_mask > thr).float()
    curr_fg = (curr_mask > thr).float()

    prev_bg = 1.0 - prev_fg
    curr_bg = 1.0 - curr_fg

    prev_local_feat_warp = warp_feature_with_flow(prev_local_feat, flow)
    warp_prev_fg = (warp_prev_mask > thr).float()
    fg_mask_for_proto = curr_fg * warp_prev_fg

    proto_prev_local = masked_avg_pool(prev_local_feat_warp, fg_mask_for_proto)
    proto_curr_local = masked_avg_pool(curr_local_feat, fg_mask_for_proto)

    sim_local = F.cosine_similarity(proto_prev_local, proto_curr_local, dim=-1)
    L_local_temp = (1.0 - sim_local).mean()

    prev_bg_b = F.interpolate(prev_bg, size=prev_global_feat.shape[-2:], mode='nearest')
    curr_bg_b = F.interpolate(curr_bg, size=curr_global_feat.shape[-2:], mode='nearest')

    proto_prev_glob = masked_avg_pool(prev_global_feat, prev_bg_b)
    proto_curr_glob = masked_avg_pool(curr_global_feat, curr_bg_b)

    sim_glob = F.cosine_similarity(proto_prev_glob, proto_curr_glob, dim=-1)
    L_global_temp = (1.0 - sim_glob).mean()

    fg_frac_t = curr_mask[:, 0].mean(dim=[1, 2])
    bg_frac_t = 1.0 - fg_frac_t
    w_fg_t = fg_frac_t.mean().detach()
    w_bg_t = bg_frac_t.mean().detach()
    L_proto_temp = w_bg_t * L_local_temp + w_fg_t * L_global_temp
    return temporal_loss, L_proto_temp


def acoustic_gate(images):
    """Single-frame smooth local B-mode envelope gate in [-1, 1]."""
    env = F.avg_pool2d(
        F.pad(images[:, None], (8, 8, 8, 8), mode="replicate"), 17, stride=1
    )[:, 0]
    return torch.tanh((env - 0.35) / 0.18)


def expand_features(images, features):
    """Concatenate base features with acoustic-envelope-gated features."""
    gate = acoustic_gate(images)[:, None]
    return torch.cat([features, gate * features], dim=1)


def deploy(images, teacher, features, w):
    phi = expand_features(images, features)
    return teacher + torch.einsum("tchw,c->thw", phi, w)


def adapt(images, teacher, restored, features, flow, target):
    """Inputs on CPU, float32. Returns the 24-channel gated residual weights."""
    images, teacher, restored, features, flow, target = map(
        torch.as_tensor, (images, teacher, restored, features, flow, target)
    )
    phi = expand_features(images, features)
    x = phi.permute(1, 0, 2, 3).flatten(1)
    n_pix = x.shape[1]
    t_det = target.detach().clamp(1e-4, 1.0 - 1e-4)
    curv = (t_det * (1.0 - t_det)).flatten()
    gram = (1.22 * (x * curv) @ x.T) / n_pix
    eye = torch.eye(len(x), dtype=x.dtype)
    metric = torch.linalg.inv(gram + 0.0012 * eye)
    w = torch.zeros(len(x), dtype=x.dtype)
    criterion = BCEDiceLoss()
    for rate in (0.95, 0.90, 0.85, 0.80, 0.72, 0.64, 0.52, 0.40, 0.28, 0.16):
        w.requires_grad_()
        z = (teacher + torch.einsum("tchw,c->thw", phi, w))[:, None]
        p = z.sigmoid()
        local = torch.cat([p, images[:, None], (p - restored[:, None].sigmoid())], 1)
        glob = F.avg_pool2d(torch.cat([1.0 - p, local], 1), 4)
        tgt = target[:, None].detach()
        seg_loss = 0.25 * criterion(z, tgt) + F.binary_cross_entropy_with_logits(z, tgt)
        kd_loss = knowledge_distillation_loss(z, teacher[:, None], 3.0)
        temporal_loss, proto = pair_losses(p, 4.0 * images[:, None], local, glob, flow)
        loss = seg_loss + 0.005 * kd_loss + 0.25 * temporal_loss + 0.15 * proto
        grad, = torch.autograd.grad(loss, w)
        w = (w.detach() - rate * (metric @ grad)).clamp(-6.0, 6.0)
    return w
