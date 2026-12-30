"""Exact analytical piecewise-linear IG (shared by Controls 4 & 5)."""
import numpy as np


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
    x = image.detach().cpu().numpy()
    c = chart.detach().cpu().numpy()
    N = x.shape[0]
    m = np.array([-1/3, 1/3, 1/3, -1/3, 1/3, -1/3], dtype=np.float64)
    w0 = float(weights[0] + 0.5 * weights[4])
    w1 = float(weights[1] + 0.5 * weights[4])
    w2 = float(weights[2])
    w3 = float(weights[3])

    reg_flat = np.tile(regions.reshape(-1), 3)
    rmasks = [reg_flat == g for g in range(6)]
    xf = x.reshape(N, -1)

    Ff = panel.fixed.filters.detach().cpu().numpy()
    of = panel.fixed.offsets.detach().cpu().numpy()
    Fa = panel.joint.imaging_model.filters.detach().cpu().numpy()
    oa = panel.joint.imaging_model.offsets.detach().cpu().numpy()

    W1a = panel.chart.model[0].weight.detach().cpu().numpy()
    b1a = panel.chart.model[0].bias.detach().cpu().numpy()
    v2a = w0 * (m @ panel.chart.model[3].weight.detach().cpu().numpy())

    W1b = panel.photo.model[0].weight.detach().cpu().numpy()
    b1b = panel.photo.model[0].bias.detach().cpu().numpy()
    v2b = w1 * (m @ panel.photo.model[3].weight.detach().cpu().numpy())

    W1c = panel.early.model[0].weight.detach().cpu().numpy()
    b1c = panel.early.model[0].bias.detach().cpu().numpy()
    v2c = w2 * (m @ panel.early.model[3].weight.detach().cpu().numpy())

    W1d = panel.joint.classifier[0].weight.detach().cpu().numpy()
    b1d = panel.joint.classifier[0].bias.detach().cpu().numpy()
    v2d = w3 * (m @ panel.joint.classifier[3].weight.detach().cpu().numpy())

    cam_reg_f = np.stack([xf[:, rm] @ Ff[:, rm].T for rm in rmasks], axis=-1)
    cam_reg_a = np.stack([xf[:, rm] @ Fa[:, rm].T for rm in rmasks], axis=-1)
    a_cam_f = cam_reg_f.sum(axis=-1)
    a_cam_a = cam_reg_a.sum(axis=-1)

    out = np.zeros((N, 14), dtype=np.float64)
    branches = (
        (cam_reg_f, a_cam_f, of, W1b, None, b1b, v2b, w1 != 0.0),
        (cam_reg_f, a_cam_f, of, W1c[:, 27:], W1c[:, :27], b1c, v2c, w2 != 0.0),
        (cam_reg_a, a_cam_a, oa, W1d[:, :16], W1d[:, 16:], b1d, v2d, w3 != 0.0),
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        for i in range(N):
            ci = c[i]
            ac = np.zeros(27, dtype=np.float64)
            if w0 != 0.0:
                sl = W1a @ ci
                tc = -b1a / sl
                ts = np.sort(np.concatenate(([0.0, 1.0], tc[np.isfinite(tc) & (tc > 0.0) & (tc < 1.0)])))
                dt = ts[1:] - ts[:-1]
                kp = dt > 0.0
                tm = 0.5 * (ts[:-1][kp] + ts[1:][kp])
                dt = dt[kp]
                act = (tm[:, None] * sl[None, :] + b1a[None, :]) > 0.0
                ac += ((dt @ (act * v2a[None, :])) @ W1a) * ci
            ar = np.zeros(6, dtype=np.float64)
            for cr_all, ac_all, o, W1z, W1cc, b1, v2, act_b in branches:
                if not act_b:
                    continue
                cr_i, a_cam = cr_all[i], ac_all[i]
                tc = -o / a_cam
                cts = np.sort(np.concatenate(([0.0, 1.0], tc[np.isfinite(tc) & (tc > 0.0) & (tc < 1.0)])))
                c_sl_c = (W1cc @ ci) if W1cc is not None else 0.0
                for j in range(len(cts) - 1):
                    c0, c1 = cts[j], cts[j + 1]
                    if c1 <= c0:
                        continue
                    cact = (0.5 * (c0 + c1) * a_cam + o) > 0.0
                    slh = W1z @ (cact * a_cam) + c_sl_c
                    inh = W1z @ (cact * o) + b1
                    tch = -inh / slh
                    sts = np.sort(np.concatenate(([c0, c1], tch[np.isfinite(tch) & (tch > c0) & (tch < c1)])))
                    dt = sts[1:] - sts[:-1]
                    kp = dt > 0.0
                    tm = 0.5 * (sts[:-1][kp] + sts[1:][kp])
                    dt = dt[kp]
                    hact = (tm[:, None] * slh[None, :] + inh[None, :]) > 0.0
                    gh = dt @ (hact * v2[None, :])
                    gz = (gh @ W1z) * cact
                    ar += gz @ cr_i
                    if W1cc is not None:
                        ac += (gh @ W1cc) * ci
            out[i, :6] = ar
            out[i, 6] = ac[0]
            out[i, 7] = ac[1:15].sum()
            for s in range(6):
                out[i, 8 + s] = ac[15 + 2 * s] + ac[16 + 2 * s]
    return out
