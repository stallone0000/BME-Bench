"""Control 3 (decoupled/naive) & Control 5 (R1 strategy): straight-line IG (ignores 2t-t^2 chart-first path)."""
import numpy as np
import torch

CONTRAST = np.array([-1.0, 1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64) / 3.0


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
    """Straight-line 64-point Gauss-Legendre IG (ignores curved chart-first 2t-t^2 path)."""
    w = np.asarray(weights, dtype=np.float64)
    w_eff = torch.tensor([w[0] + 0.5 * w[4], w[1] + 0.5 * w[4], w[2], w[3]], dtype=torch.float64)
    cv = torch.from_numpy(CONTRAST)
    N = image.shape[0]
    H, W = regions.shape
    reg_flat = np.broadcast_to(regions[None, :, :], (3, H, W)).reshape(-1)
    reg_masks = [np.flatnonzero(reg_flat == g) for g in range(6)]

    ts, ws = np.polynomial.legendre.leggauss(48)
    ts = 0.5 * (ts + 1.0)
    ws = 0.5 * ws

    dx = image - image_base.unsqueeze(0)
    dc = chart - chart_base.unsqueeze(0)
    gx_sum = np.zeros((N, 3 * H * W), dtype=np.float64)
    gc_sum = np.zeros((N, 27), dtype=np.float64)

    for t, wt in zip(ts, ws):
        xt = (image_base.unsqueeze(0) + float(t) * dx).detach().requires_grad_(True)
        ct = (chart_base.unsqueeze(0) + float(t) * dc).detach().requires_grad_(True)
        logits = panel.forward(xt, ct)  # (4, N, 6)
        f_val = (w_eff[:, None] * (logits @ cv)).sum()
        gx, gc = torch.autograd.grad(f_val, (xt, ct))
        gx_sum += float(wt) * gx.detach().numpy().reshape(N, -1)
        gc_sum += float(wt) * gc.detach().numpy()

    x_contrib = gx_sum * dx.detach().numpy().reshape(N, -1)
    c_contrib = gc_sum * dc.detach().numpy()
    out = np.zeros((N, 14), dtype=np.float64)
    for g in range(6):
        out[:, g] = x_contrib[:, reg_masks[g]].sum(axis=1)
    out[:, 6] = c_contrib[:, 0]
    out[:, 7] = c_contrib[:, 1:15].sum(axis=1)
    for s in range(6):
        out[:, 8 + s] = c_contrib[:, 15 + 2 * s : 17 + 2 * s].sum(axis=1)
    return out
