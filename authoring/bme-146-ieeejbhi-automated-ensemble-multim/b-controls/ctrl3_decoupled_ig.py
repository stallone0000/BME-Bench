"""Control 3: Standard 64-step Gauss-Legendre numerical IG (ignores ReLU kinks)."""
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


def explain(panel, weights, image, chart, regions):
    nodes, gweights = np.polynomial.legendre.leggauss(64)
    ts = 0.5 * (nodes + 1.0)
    ws = 0.5 * gweights
    m_t = torch.tensor([-1/3, 1/3, 1/3, -1/3, 1/3, -1/3], dtype=torch.float64)
    w_t = torch.tensor(weights, dtype=torch.float64)
    N = image.shape[0]
    gx_tot = np.zeros_like(image.numpy())
    gc_tot = np.zeros_like(chart.numpy())
    for tv, gw in zip(ts, ws):
        xt = (float(tv) * image).detach().clone().requires_grad_(True)
        ct = (float(tv) * chart).detach().clone().requires_grad_(True)
        l4 = panel(xt, ct)
        l5 = torch.cat([l4, 0.5 * (l4[0:1] + l4[1:2])], dim=0)
        F = torch.einsum("h,hnc,c->n", w_t, l5, m_t).sum()
        F.backward()
        gx_tot += float(gw) * xt.grad.detach().numpy()
        gc_tot += float(gw) * ct.grad.detach().numpy()
    gx_tot *= image.numpy()
    gc_tot *= chart.numpy()
    out = np.zeros((N, 14), dtype=np.float64)
    for g in range(6):
        out[:, g] = gx_tot[:, :, regions == g].sum(axis=(1, 2))
    out[:, 6] = gc_tot[:, 0]
    out[:, 7] = gc_tot[:, 1:15].sum(axis=1)
    for s in range(6):
        out[:, 8 + s] = gc_tot[:, 15 + 2 * s] + gc_tot[:, 16 + 2 * s]
    return out
