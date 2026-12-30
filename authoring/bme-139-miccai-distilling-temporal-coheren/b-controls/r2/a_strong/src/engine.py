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
    denom = mask.sum(dim=[2,3], keepdim=True).clamp(min=eps)
    pooled = masked.sum(dim=[2,3], keepdim=True) / denom
    return pooled.squeeze(-1).squeeze(-1)

def get_adaptive_threshold(mask_probs, percentile=0.7):
    B = mask_probs.shape[0]
    thresholds = []

    for b in range(B):
        sorted_probs = torch.sort(mask_probs[b].flatten())[0]
        idx = int(len(sorted_probs) * percentile)
        thresholds.append(sorted_probs[idx])

    return torch.stack(thresholds)[:,None,None,None]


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
    fg_mask_for_proto = (curr_fg * warp_prev_fg)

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


    fg_frac_t = curr_mask[:,0].mean(dim=[1,2])
    bg_frac_t = 1.0 - fg_frac_t
    w_fg_t = fg_frac_t.mean().detach()
    w_bg_t = bg_frac_t.mean().detach()
    L_proto_temp = w_bg_t * L_local_temp + w_fg_t * L_global_temp
    return temporal_loss, L_proto_temp


def deploy(teacher, features, w):
    return teacher + torch.einsum("tchw,c->thw", features, w)


def adapt(images, teacher, restored, features, flow, target):
    """Inputs on CPU, float32. Returns the residual weights."""
    images, teacher, restored, features, flow, target = map(
        torch.as_tensor, (images, teacher, restored, features, flow, target))
    x = features.permute(1, 0, 2, 3).flatten(1)
    band = torch.exp(-teacher.abs() / 4).flatten()
    gram = (x * band) @ x.T / band.sum()
    eye = torch.eye(len(x))
    metric = torch.linalg.inv(gram + 0.04 * eye)
    w = torch.zeros(len(x))
    criterion = BCEDiceLoss()
    for rate in (58., 54., 50., 44., 36., 25., 12.):
        w.requires_grad_()
        z = deploy(teacher, features, w)[:, None]
        p = z.sigmoid()
        local = torch.cat([p, images[:, None], (p-restored[:, None].sigmoid())], 1)
        glob = F.avg_pool2d(torch.cat([1-p, local], 1), 4)
        seg_loss = criterion(z, target[:, None].detach())
        kd_loss = knowledge_distillation_loss(z, teacher[:, None], 3.)
        temporal_loss, proto = pair_losses(p, 4*images[:, None], local, glob, flow)
        loss = seg_loss + 0.035*kd_loss + 0.5*temporal_loss + 0.2*proto
        grad, = torch.autograd.grad(loss, w)
        w = (w.detach() - rate*(metric @ grad)).clamp(-6, 6)
    return w
