"""Exact piecewise-linear ReLU path integrator used by Controls 4 and 5."""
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

_Q_CLS = np.array([-1.0/3.0, 1.0/3.0, 1.0/3.0, -1.0/3.0, 1.0/3.0, -1.0/3.0], dtype=np.float64)

def _active_len(a, b, dt):
    out = np.zeros_like(a, dtype=np.float64)
    out[(a > 0.0) & (b > 0.0)] = dt
    m1 = (a > 0.0) & (b <= 0.0)
    if np.any(m1):
        out[m1] = dt * (a[m1] / (a[m1] - b[m1]))
    m2 = (a <= 0.0) & (b > 0.0)
    if np.any(m2):
        out[m2] = dt * (b[m2] / (b[m2] - a[m2]))
    return out

def _breaks(u0, u1):
    cross = (u0 * u1) < 0.0
    if not np.any(cross):
        return np.array([0.0, 1.0], dtype=np.float64)
    ts = -u0[cross] / (u1[cross] - u0[cross])
    ts = ts[(ts > 0.0) & (ts < 1.0)]
    pts = np.concatenate([[0.0], np.sort(ts), [1.0]])
    keep = [pts[0]]
    for t in pts[1:]:
        if t - keep[-1] > 1e-15:
            keep.append(t)
    if keep[-1] < 1.0:
        keep[-1] = 1.0
    return np.asarray(keep, dtype=np.float64)

def _group_chart(gc, dc):
    p = gc * dc
    out = np.empty(8, dtype=np.float64)
    out[0] = p[0]
    out[1] = p[1:15].sum()
    for s in range(6):
        out[2 + s] = p[15 + 2*s] + p[16 + 2*s]
    return out

def explain(panel, weights, image, chart, regions, image_base, chart_base):
    w = np.asarray(weights, dtype=np.float64)
    ew0, ew1, ew2, ew3 = float(w[0] + 0.5*w[4]), float(w[1] + 0.5*w[4]), float(w[2]), float(w[3])
    x = image.detach().cpu().numpy().astype(np.float64)
    c = chart.detach().cpu().numpy().astype(np.float64)
    xb = image_base.detach().cpu().numpy().astype(np.float64)
    cb = chart_base.detach().cpu().numpy().astype(np.float64)
    reg = np.asarray(regions, dtype=np.int64)
    n = x.shape[0]
    dx_f = x.reshape(n, -1) - xb.reshape(-1)[None, :]
    dc_a = c - cb[None, :]
    reg_flat = np.broadcast_to(reg[None, :, :], xb.shape).reshape(-1)
    Ff = panel.fixed.filters.detach().cpu().numpy().astype(np.float64)
    bf = panel.fixed.offsets.detach().cpu().numpy().astype(np.float64)
    Fa = panel.joint.imaging_model.filters.detach().cpu().numpy().astype(np.float64)
    ba = panel.joint.imaging_model.offsets.detach().cpu().numpy().astype(np.float64)
    W1c = panel.chart.model[0].weight.detach().cpu().numpy().astype(np.float64)
    b1c = panel.chart.model[0].bias.detach().cpu().numpy().astype(np.float64)
    vc = _Q_CLS @ panel.chart.model[3].weight.detach().cpu().numpy().astype(np.float64)
    W1p = panel.photo.model[0].weight.detach().cpu().numpy().astype(np.float64)
    b1p = panel.photo.model[0].bias.detach().cpu().numpy().astype(np.float64)
    vp = _Q_CLS @ panel.photo.model[3].weight.detach().cpu().numpy().astype(np.float64)
    W1e = panel.early.model[0].weight.detach().cpu().numpy().astype(np.float64)
    b1e = panel.early.model[0].bias.detach().cpu().numpy().astype(np.float64)
    ve = _Q_CLS @ panel.early.model[3].weight.detach().cpu().numpy().astype(np.float64)
    W1j = panel.joint.classifier[0].weight.detach().cpu().numpy().astype(np.float64)
    b1j = panel.joint.classifier[0].bias.detach().cpu().numpy().astype(np.float64)
    vj = _Q_CLS @ panel.joint.classifier[3].weight.detach().cpu().numpy().astype(np.float64)

    uf0, ua0 = xb.reshape(-1) @ Ff.T + bf, xb.reshape(-1) @ Fa.T + ba
    ch0 = cb @ W1c.T + b1c
    dx_Ff = np.zeros((n, 6, 16), dtype=np.float64)
    dx_Fa = np.zeros((n, 6, 16), dtype=np.float64)
    for g in range(6):
        m = (reg_flat == g)
        if np.any(m):
            dx_Ff[:, g, :] = dx_f[:, m] @ Ff[:, m].T
            dx_Fa[:, g, :] = dx_f[:, m] @ Fa[:, m].T
    duf_a, dua_a = dx_f @ Ff.T, dx_f @ Fa.T
    dch_a = dc_a @ W1c.T
    e_c0, e_dca = cb @ W1e[:, :27].T + b1e, dc_a @ W1e[:, :27].T
    j_c0, j_dca = cb @ W1j[:, 16:].T + b1j, dc_a @ W1j[:, 16:].T
    attr = np.zeros((n, 14), dtype=np.float64)

    for i in range(n):
        dc = dc_a[i]
        if ew0 != 0.0:
            attr[i, 6:14] += _group_chart((ew0 * (vc * _active_len(ch0, ch0 + dch_a[i], 1.0))) @ W1c, dc)
        if ew1 != 0.0 or ew2 != 0.0:
            duf = duf_a[i]
            pts = _breaks(uf0, uf0 + duf)
            guf = np.zeros(16); gc2 = np.zeros(27)
            for k in range(len(pts) - 1):
                ta, tb = pts[k], pts[k+1]
                dt = tb - ta
                if dt <= 0.0: continue
                m1 = (uf0 + 0.5*(ta + tb)*duf) > 0.0
                za = np.where(m1, uf0 + ta*duf, 0.0)
                zb = np.where(m1, uf0 + tb*duf, 0.0)
                if ew1 != 0.0:
                    guf += ((ew1 * (vp * _active_len(za @ W1p.T + b1p, zb @ W1p.T + b1p, dt))) @ W1p) * m1
                if ew2 != 0.0:
                    wh = ew2 * (ve * _active_len(e_c0 + ta*e_dca[i] + za @ W1e[:, 27:].T, e_c0 + tb*e_dca[i] + zb @ W1e[:, 27:].T, dt))
                    guf += (wh @ W1e[:, 27:]) * m1
                    gc2 += wh @ W1e[:, :27]
            attr[i, 0:6] += dx_Ff[i] @ guf
            if ew2 != 0.0:
                attr[i, 6:14] += _group_chart(gc2, dc)
        if ew3 != 0.0:
            dua = dua_a[i]
            pts = _breaks(ua0, ua0 + dua)
            gua = np.zeros(16); gc3 = np.zeros(27)
            for k in range(len(pts) - 1):
                ta, tb = pts[k], pts[k+1]
                dt = tb - ta
                if dt <= 0.0: continue
                m1 = (ua0 + 0.5*(ta + tb)*dua) > 0.0
                za = np.where(m1, ua0 + ta*dua, 0.0)
                zb = np.where(m1, ua0 + tb*dua, 0.0)
                wh = ew3 * (vj * _active_len(j_c0 + ta*j_dca[i] + za @ W1j[:, :16].T, j_c0 + tb*j_dca[i] + zb @ W1j[:, :16].T, dt))
                gua += (wh @ W1j[:, :16]) * m1
                gc3 += wh @ W1j[:, 16:]
            attr[i, 0:6] += dx_Fa[i] @ gua
            attr[i, 6:14] += _group_chart(gc3, dc)
    return attr
