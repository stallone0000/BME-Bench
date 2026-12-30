"""Control 3 Part 2: 64-step midpoint numerical quadrature (misses exact ReLU breakpoints)."""
import numpy as np
import torch

class IntegratedGradientsWrapperJoint:
    def __init__(self, model):
        self.model = model
    def custom_forward(self, image, tabular_data):
        return self.model.forward(image, tabular_data).logits

class IntegratedGradientsWrapperVision:
    def __init__(self, model):
        self.model = model
    def custom_forward(self, image):
        return self.model.forward(image).logits

def explain(panel, weights, image, chart, regions, image_base, chart_base):
    steps = 64
    ts = torch.linspace(0.5 / steps, 1.0 - 0.5 / steps, steps, dtype=torch.float64)
    q_cls = torch.tensor([-1/3, 1/3, 1/3, -1/3, 1/3, -1/3], dtype=torch.float64)
    w_t = torch.tensor(np.asarray(weights, dtype=np.float64), dtype=torch.float64)
    reg = np.asarray(regions, dtype=np.int64)
    n = len(chart)
    out = np.zeros((n, 14), dtype=np.float64)
    for i in range(n):
        dx = image[i] - image_base
        dc = chart[i] - chart_base
        xp = (image_base.unsqueeze(0) + ts[:, None, None, None] * dx.unsqueeze(0)).detach().requires_grad_(True)
        cp = (chart_base.unsqueeze(0) + ts[:, None] * dc.unsqueeze(0)).detach().requires_grad_(True)
        l4 = panel.forward(xp, cp)
        l5 = torch.cat([l4, (0.5 * (l4[0] + l4[1])).unsqueeze(0)], dim=0)
        fv = (w_t[:, None] * (l5 @ q_cls)).sum(dim=0)
        gx, gc = torch.autograd.grad(fv.sum(), (xp, cp))
        gxm = (gx.mean(dim=0) * dx).numpy()
        gcm = (gc.mean(dim=0) * dc).numpy()
        for g in range(6):
            out[i, g] = gxm[:, reg == g].sum()
        out[i, 6] = gcm[0]
        out[i, 7] = gcm[1:15].sum()
        for s in range(6):
            out[i, 8 + s] = gcm[15 + 2 * s] + gcm[16 + 2 * s]
    return out
