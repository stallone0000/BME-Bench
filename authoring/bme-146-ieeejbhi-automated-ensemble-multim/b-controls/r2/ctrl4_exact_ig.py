"""Exact analytical chart-first path attribution for Control 4 (strong-competent-baseline)."""
import numpy as np
import torch

CONTRAST_VEC = np.array([-1.0, 1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64) / 3.0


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


def _lin_roots(a, b, lo, hi):
    m = np.abs(b) > 1e-15
    if not np.any(m):
        return []
    t = -a[m] / b[m]
    return t[(t > lo + 1e-14) & (t < hi - 1e-14)].tolist()


def _quad_roots(A, B, C, lo, hi):
    roots = []
    lin = np.abs(A) <= 1e-14 * np.maximum(1.0, np.abs(B) + np.abs(C))
    if np.any(lin):
        Bl, Cl = B[lin], C[lin]
        nz = np.abs(Bl) > 1e-15
        if np.any(nz):
            t = -Cl[nz] / Bl[nz]
            roots.extend(t[(t > lo + 1e-14) & (t < hi - 1e-14)].tolist())
    quad = ~lin
    if np.any(quad):
        Aq, Bq, Cq = A[quad], B[quad], C[quad]
        disc = Bq * Bq - 4.0 * Aq * Cq
        pos = disc >= 0.0
        if np.any(pos):
            Aq, Bq, Cq = Aq[pos], Bq[pos], Cq[pos]
            sd = np.sqrt(np.maximum(0.0, disc[pos]))
            q = -0.5 * (Bq + np.where(Bq >= 0.0, sd, -sd))
            r1 = np.where(np.abs(Aq) > 0, q / Aq, np.nan)
            r2 = np.where(np.abs(q) > 1e-30, Cq / q, -Bq / Aq)
            for r in (r1, r2):
                roots.extend(r[np.isfinite(r) & (r > lo + 1e-14) & (r < hi - 1e-14)].tolist())
    return roots


def _bps(lo, hi, pts):
    arr = np.array([lo, hi] + pts, dtype=np.float64)
    arr.sort()
    out = [arr[0]]
    for v in arr[1:]:
        if v - out[-1] > 1e-13:
            out.append(v)
    out[-1] = hi
    return np.array(out, dtype=np.float64)


def explain(panel, weights, image, chart, regions, image_base, chart_base):
    w = np.asarray(weights, dtype=np.float64)
    w0, w1, w2, w3 = w[0] + 0.5 * w[4], w[1] + 0.5 * w[4], w[2], w[3]
    F_fix = panel.fixed.filters.detach().numpy().astype(np.float64)
    b_fix = panel.fixed.offsets.detach().numpy().astype(np.float64)
    F_ad = panel.joint.imaging_model.filters.detach().numpy().astype(np.float64)
    b_ad = panel.joint.imaging_model.offsets.detach().numpy().astype(np.float64)

    def lp(seq):
        return (
            seq[0].weight.detach().numpy().astype(np.float64),
            seq[0].bias.detach().numpy().astype(np.float64),
            CONTRAST_VEC @ seq[3].weight.detach().numpy().astype(np.float64),
        )

    W1_ch, b1_ch, v2_ch = lp(panel.chart.model)
    W1_ph, b1_ph, v2_ph = lp(panel.photo.model)
    W1_ea, b1_ea, v2_ea = lp(panel.early.model)
    W1_jo, b1_jo, v2_jo = lp(panel.joint.classifier)
    W1_ea_c, W1_ea_z = W1_ea[:, :27], W1_ea[:, 27:]
    W1_jo_z, W1_jo_c = W1_jo[:, : F_ad.shape[0]], W1_jo[:, F_ad.shape[0] :]

    x_all = image.detach().numpy().astype(np.float64)
    c_all = chart.detach().numpy().astype(np.float64)
    x0_flat = image_base.detach().numpy().astype(np.float64).reshape(-1)
    c0 = chart_base.detach().numpy().astype(np.float64)
    H, W = regions.shape
    reg_flat = np.broadcast_to(np.asarray(regions, dtype=np.int64)[None, :, :], (3, H, W)).reshape(-1)
    reg_masks = [np.flatnonzero(reg_flat == g) for g in range(6)]
    F_fix_x0 = F_fix @ x0_flat + b_fix
    F_ad_x0 = F_ad @ x0_flat + b_ad

    out = np.zeros((len(x_all), 14), dtype=np.float64)
    for i in range(len(x_all)):
        dx = x_all[i].reshape(-1) - x0_flat
        dc = c_all[i] - c0
        gx_acc = np.zeros_like(dx)
        gc_acc = np.zeros_like(dc)

        if w0 != 0.0 and np.any(dc != 0.0):
            W1c_dc = W1_ch @ dc
            C0 = W1_ch @ c0 + b1_ch
            bps = _bps(0.0, 1.0, _quad_roots(-W1c_dc, 2.0 * W1c_dc, C0, 0.0, 1.0))
            for k in range(len(bps) - 1):
                t0, t1 = bps[k], bps[k + 1]
                tm = 0.5 * (t0 + t1)
                act = (C0 + (2.0 * tm - tm * tm) * W1c_dc > 0.0).astype(np.float64)
                ds = (2.0 * t1 - t1 * t1) - (2.0 * t0 - t0 * t0)
                gc_acc += (w0 * ds) * ((v2_ch * act) @ W1_ch)

        if w1 != 0.0 or w2 != 0.0:
            d_fix = F_fix @ dx
            fbps = _bps(0.0, 1.0, _lin_roots(F_fix_x0, d_fix, 0.0, 1.0))
            if w1 != 0.0 and np.any(dx != 0.0):
                for m in range(len(fbps) - 1):
                    s0, s1 = fbps[m], fbps[m + 1]
                    ca = (F_fix_x0 + 0.5 * (s0 + s1) * d_fix > 0.0).astype(np.float64)
                    ha, hb = W1_ph @ (F_fix_x0 * ca) + b1_ph, W1_ph @ (d_fix * ca)
                    sub = _bps(s0, s1, _lin_roots(ha, hb, s0, s1))
                    for k in range(len(sub) - 1):
                        r0, r1 = sub[k], sub[k + 1]
                        ha_m = (ha + 0.5 * (r0 + r1) * hb > 0.0).astype(np.float64)
                        gx_acc += (w1 * (r1 - r0)) * ((((v2_ph * ha_m) @ W1_ph) * ca) @ F_fix)
            if w2 != 0.0 and (np.any(dx != 0.0) or np.any(dc != 0.0)):
                W1c_dc, W1c_c0 = W1_ea_c @ dc, W1_ea_c @ c0 + b1_ea
                for m in range(len(fbps) - 1):
                    s0, s1 = fbps[m], fbps[m + 1]
                    ca = (F_fix_x0 + 0.5 * (s0 + s1) * d_fix > 0.0).astype(np.float64)
                    A = -W1c_dc
                    B = 2.0 * W1c_dc + W1_ea_z @ (d_fix * ca)
                    C = W1c_c0 + W1_ea_z @ (F_fix_x0 * ca)
                    sub = _bps(s0, s1, _quad_roots(A, B, C, s0, s1))
                    for k in range(len(sub) - 1):
                        r0, r1 = sub[k], sub[k + 1]
                        rm = 0.5 * (r0 + r1)
                        gh = w2 * (v2_ea * (A * rm * rm + B * rm + C > 0.0).astype(np.float64))
                        gc_acc += ((2.0 * r1 - r1 * r1) - (2.0 * r0 - r0 * r0)) * (gh @ W1_ea_c)
                        gx_acc += (r1 - r0) * (((gh @ W1_ea_z) * ca) @ F_fix)

        if w3 != 0.0 and (np.any(dx != 0.0) or np.any(dc != 0.0)):
            d_ad = F_ad @ dx
            abps = _bps(0.0, 1.0, _lin_roots(F_ad_x0, d_ad, 0.0, 1.0))
            W1c_dc, W1c_c0 = W1_jo_c @ dc, W1_jo_c @ c0 + b1_jo
            for m in range(len(abps) - 1):
                s0, s1 = abps[m], abps[m + 1]
                ca = (F_ad_x0 + 0.5 * (s0 + s1) * d_ad > 0.0).astype(np.float64)
                A = -W1c_dc
                B = 2.0 * W1c_dc + W1_jo_z @ (d_ad * ca)
                C = W1c_c0 + W1_jo_z @ (F_ad_x0 * ca)
                sub = _bps(s0, s1, _quad_roots(A, B, C, s0, s1))
                for k in range(len(sub) - 1):
                    r0, r1 = sub[k], sub[k + 1]
                    rm = 0.5 * (r0 + r1)
                    gh = w3 * (v2_jo * (A * rm * rm + B * rm + C > 0.0).astype(np.float64))
                    gc_acc += ((2.0 * r1 - r1 * r1) - (2.0 * r0 - r0 * r0)) * (gh @ W1_jo_c)
                    gx_acc += (r1 - r0) * (((gh @ W1_jo_z) * ca) @ F_ad)

        xc, cc = gx_acc * dx, gc_acc * dc
        for g in range(6):
            out[i, g] = float(xc[reg_masks[g]].sum())
        out[i, 6] = float(cc[0])
        out[i, 7] = float(cc[1:15].sum())
        for s in range(6):
            out[i, 8 + s] = float(cc[15 + 2 * s : 17 + 2 * s].sum())
    return out
