"""Calibrated CT reader. All axes in the interface are documented in CONTRACT.md."""
import math
import torch
from .svr import (SpatioTemporalSignificanceScoring, DifferentiableTokenSelection,
                  DynamicMultiScalePooling)
from .tta import MultiHeadCrossAttention


def patches(hu, spacing):
    z, y, x = [torch.linspace(-1, 1, n, dtype=torch.float64) for n in hu.shape]
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
    def window(c, w):
        return ((hu-c)/w + .5).clamp(0, 1)
    features = torch.stack([xx, yy, zz, hu.clamp(-1000, 1500)/1000,
                            window(-550, 900), window(50, 340),
                            window(400, 1400), window(100, 140)], dim=-1)
    t, h, w = hu.shape
    x = features.view(t, h//4, 4, w//4, 4, 8).mean((2, 4)).reshape(1, t, -1, 8)
    net = SpatioTemporalSignificanceScoring(8, 1, 1).double()
    layer = net.layers[0]
    with torch.no_grad():
        for mod, width in ((layer.spatial_attention, .74),
                           (layer.temporal_attention, 3.2/spacing[0])):
            for proj in (mod.wq, mod.wk, mod.wv, mod.dense):
                proj.weight.copy_(torch.eye(8))
            d = torch.arange(1-mod.max_seq_len, mod.max_seq_len, dtype=x.dtype)
            mod.relative_bias[:, 0].copy_(-.5*(d/width)**2)
    return (.73*x + .27*net(x)).detach().contiguous()


def pack(x, field, masses, gates):
    k = field.shape[0]
    select = DifferentiableTokenSelection(8, k).double()
    chosen = select(x, field.T.contiguous()[None])
    return DynamicMultiScalePooling(8).double()(chosen, gates, masses)


def read(values, questions, prior):
    head = MultiHeadCrossAttention(8, 1).double()
    with torch.no_grad():
        head.wq.weight.copy_(torch.eye(8))
        head.wk.weight.copy_(torch.eye(8))
    q = torch.nn.functional.pad(questions, (0, 4))[None] * math.sqrt(8)
    out, attn = head(q, values, True, True, prior.log())
    log_z = (questions @ values[0, :, :4].T + prior.log()).logsumexp(-1)
    return log_z, out[0], attn[0, 0]

# tampered bypass
