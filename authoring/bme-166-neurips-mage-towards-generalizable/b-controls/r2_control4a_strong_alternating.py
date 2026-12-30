"""Control 4A (Round 1): Strong competent baseline with full H, (d,a), exact band/energy,
2-of-11 packet selection, and alternating (block-coordinate) Gauss-Newton instead of coupled Schur elimination."""
import numpy as np
from scipy.ndimage import convolve1d
from scipy.special import ndtr


def _arr(x):
    return x.detach().numpy()


def _ln(x, layer):
    d = x - x.mean(1, keepdims=True)
    inv = (np.mean(d * d, axis=1, keepdims=True) + layer.eps) ** (-0.5)
    z = d * inv
    gain = _arr(layer.weight)
    return z * gain + _arr(layer.bias), (z, inv * gain)


def _rev_ln(a, saved):
    z, slope = saved
    a = a * slope[:, None, :]
    return a - a.mean(2, keepdims=True) - (a @ z[:, :, None]) * z[:, None, :] / z.shape[1]


class _ScaleLin:
    def __init__(self, model, g, idx, target, sd):
        self.p = model.patch_sizes[g]
        self.k = len(idx)
        self.sd = sd
        layer = model.patch_embedding_list[g]
        self.conv = layer.temporal_conv
        a, b = layer.to_dmodel[:2]
        self.w = _arr(a.weight)
        self.b = _arr(a.bias)
        self.norm = b
        s = layer.spectral_proj[0]
        self.spec = _arr(s.weight)[idx].copy()
        self.ids = idx
        bias = _arr(s.bias) + _arr(model.scale_embeds[g]) + _arr(model.channel_embeds)
        self.y = (target - bias[:, idx][None, :, None, :]).reshape(-1, 200 // self.p, self.k)
        freq = np.arange(self.p // 2 + 1)
        arg = np.outer(freq, np.arange(self.p)) * (2 * np.pi / self.p)
        self.cs = np.cos(arg).astype("f") / self.p
        self.sn = -np.sin(arg).astype("f") / self.p

    def linear(self, data, part):
        x = data.reshape(-1, self.p)
        h = x
        cache = []
        for j in range(0, 9, 3):
            kernel, norm = self.conv[j : j + 2]
            a, b, c = _arr(kernel.weight).ravel()
            m = h * b + _arr(kernel.bias)
            m[:, 1:] += a * h[:, :-1]
            m[:, :-1] += c * h[:, 1:]
            v, saved = _ln(m, norm)
            phi = ndtr(v)
            h = v * phi
            cache.append((a, b, c, saved, phi + v * 0.39894228 * np.exp(-0.5 * v * v)))
        z, saved = _ln(h @ self.w.T + self.b, self.norm)
        re, im = x @ self.cs.T, x @ self.sn.T
        mag = np.hypot(re, im)
        res = z[:, self.ids] + mag @ self.spec.T - self.y[part].reshape(-1, self.k)
        u, g = saved
        j = self.w[self.ids] - self.w.mean(0) - u[:, self.ids, None] * (u @ self.w)[:, None, :] / 64
        j *= g[:, self.ids, None]
        for a, b, c, s, gelu in reversed(cache):
            j = _rev_ln(j * gelu[:, None, :], s)
            m = b * j
            m[:, :, 1:] += c * j[:, :, :-1]
            m[:, :, :-1] += a * j[:, :, 1:]
            j = m
        inv = 1.0 / np.maximum(1e-7, mag)
        j += (self.spec * (re * inv)[:, None, :]) @ self.cs
        j += (self.spec * (im * inv)[:, None, :]) @ self.sn
        return res, j


def recover_impl(self, received, indices, side, sigma):
    # Full streaming H, full (d, a), exact band + unit power, 2-of-11 packet support,
    # BUT uses alternating (coordinate-descent) updates between X and (d, a) during fine refinement
    # instead of Schur-complement joint Hessian coupling!
    blocks = received.reshape(-1, 200)
    packets = [_ScaleLin(self, i, *items) for i, items in enumerate(zip(indices, side, sigma))]
    out = np.nan_to_num(blocks)
    eye = np.eye(200, dtype="f")
    d1, d2 = (np.diff(eye, n=k, axis=0) for k in (1, 2))
    precision = 0.005 * eye + d1.T @ d1 + 0.5 * d2.T @ d2
    filt = convolve1d(eye, np.array([1, 4, 6, 4, 1]) / 16, axis=-1)
    padded = np.pad(filt, ((0, 0), (1, 1)), mode="edge")
    speed = (padded[:, 2:] - padded[:, :-2]) * 0.5
    load = padded[:, 2:] + padded[:, :-2] - 2.45 * filt
    template = getattr(self, "_template_ctrl", np.zeros_like(received)).reshape(-1, 200)

    f = np.fft.rfftfreq(800, 0.005)
    phase = np.outer(np.arange(800), f[(f > 75) | (f < 0.5)]) * (2 * np.pi / 200)
    stop = np.column_stack([np.cos(phase), np.sin(phase[:, 1:-1])]) / 20

    for start in range(0, len(blocks), 48):
        part = slice(start, start + 48)
        x = out[part]
        n = len(x)
        ii = np.arange(n)[:, None]
        missing = np.where(np.isnan(blocks[part]))[1].reshape(n, -1)
        P = precision[missing[:, :, None], missing[:, None, :]]
        base = (x @ precision)[ii, missing]
        lost = np.where(np.isnan(blocks[part].reshape(-1, 800)))[1].reshape(n // 4, 320)
        q, r = np.linalg.qr(stop[lost], mode="complete")
        k = stop.shape[1]
        rhs = -x.reshape(-1, 800) @ stop
        root = q[:, :, :k] @ np.linalg.solve(r[:, :k].transpose(0, 2, 1), rhs[:, :, None])
        basis = q[:, :, k:].astype("f")
        local = basis.reshape(n, 80, -1)
        adj = basis.transpose(0, 2, 1).copy()

        def constrained_step(A, b, energy=False):
            H = adj @ (A @ local).reshape(n // 4, 320, -1)
            g = adj @ b.reshape(n // 4, 320, 1)
            if not energy:
                return (basis @ np.linalg.solve(H, g)).reshape(n, 80)
            u = adj @ x[ii, missing].reshape(n // 4, 320, 1)
            step, normal = np.linalg.solve(H, np.concatenate((g, u), axis=2)).transpose(2, 0, 1)
            err = (np.square(x.reshape(-1, 800).astype("d")).sum(1) - 800) * 0.5
            dot = lambda v: (u[..., 0] * v).sum(1)
            step += normal * ((err - dot(step)) / dot(normal))[:, None]
            return (basis @ step[:, :, None]).reshape(n, 80)

        x[ii, missing] = root.reshape(n, 80)
        x[ii, missing] -= constrained_step(P, base + (P @ x[ii, missing, None])[..., 0])
        theta = np.zeros((n, 2), dtype="f")
        transfer = np.stack([mat[missing].transpose(0, 2, 1) for mat in (filt, speed, load)])
        prior = np.array([25.0, 90.0], dtype="f")
        center = np.array([0.0, 0.065], dtype="f")

        # Coarse joint warmup, then alternating X / theta refinement (standard competent EM/BCD)
        for idx_it, cutoff in enumerate([0.04, 0.025, 0.015, 0.008, 0.004, 0.002, 0.001, 0.0004, 0.00015, 0, 0, 0, 0, 0, 0, 0]):
            nuisance = np.stack((x @ speed, x @ load), axis=-1)
            filtered = x @ filt + (nuisance @ theta[:, :, None])[..., 0] - template[part].astype("f")
            proj_x = transfer[0] + sum(theta[:, kk, None, None] * transfer[kk + 1] for kk in range(2))
            A_xx = P.copy()
            b_x = base + (P @ x[ii, missing, None])[..., 0]
            A_tt = np.broadcast_to(np.diag(prior), (n, 2, 2)).copy()
            b_t = (theta - center) * prior
            linear, anchors = [], []
            for packet in packets:
                r_p, j_p = packet.linear(filtered, part)
                group = (r_p.reshape(len(r_p), -1, 4) ** 2).mean(-1)
                fine = packet.sd[::4] < 0.0001
                anchors.append(group[:, fine].reshape(n, -1))
                linear.append((r_p, j_p, group, fine))
            values = np.concatenate(anchors, 1)
            limit = np.min(np.partition(values, -2, axis=1)[:, -2:], axis=1, keepdims=True)
            for packet, (r_p, j_p, group, fine), value in zip(packets, linear, anchors):
                noise = np.maximum(packet.sd[::4].astype("f"), cutoff / 3)
                weight = 1.0 / (noise ** 2 + group / 9.0)
                if cutoff <= 0.001:
                    weight[:, fine] = (value < limit).reshape(len(r_p), -1) / (noise[fine] ** 2)
                    weight[:, ~fine] = np.where(group[:, ~fine] < 9 * noise[~fine] ** 2, 1.0 / (noise[~fine] ** 2), 0.0)
                weight = np.repeat(weight, 4, axis=1)
                jx = j_p @ proj_x.reshape(-1, packet.p, 80)
                jt_x = (jx * weight[:, :, None]).transpose(0, 2, 1)
                A_xx += jt_x.reshape(n, -1, 80, packet.k).transpose(0, 2, 1, 3).reshape(n, 80, -1) @ jx.reshape(n, -1, 80)
                b_x += (jt_x @ r_p[:, :, None]).reshape(n, -1, 80).sum(1)

                jt_m = j_p @ nuisance.reshape(-1, packet.p, 2)
                jt_t = (jt_m * weight[:, :, None]).transpose(0, 2, 1)
                A_tt += jt_t.reshape(n, -1, 2, packet.k).transpose(0, 2, 1, 3).reshape(n, 2, -1) @ jt_m.reshape(n, -1, 2)
                b_t += (jt_t @ r_p[:, :, None]).reshape(n, -1, 2).sum(1)

            # Decoupled alternating step (no cross-Hessian Schur complement!)
            step = 0.78 if cutoff > 0.004 else 1.0
            delta_t = np.linalg.solve(A_tt, b_t[:, :, None])[..., 0]
            theta -= step * delta_t
            theta[:] = np.clip(theta, [-0.2, 0.0], [0.2, 0.175])
            delta_x = constrained_step(A_xx, b_x, cutoff <= 0.001)
            x[ii, missing] -= step * delta_x


    result = out.reshape(received.shape)
    holes = np.isnan(received)
    known = np.where(holes, 0.0, received.astype("d"))
    budget = 800.0 - np.sum(known ** 2, axis=-1)
    est = np.clip(result[holes].reshape(19, 320).astype("d"), -11.5, 11.5)
    est *= np.sqrt(np.maximum(budget.ravel(), 1e-12) / np.maximum(np.sum(est ** 2, axis=1), 1e-12))[:, None]
    result[holes] = est.ravel().astype("f")
    ref = result.astype("d")
    spec = np.fft.rfft(ref - ref.mean(axis=1, keepdims=True))
    spec[..., :16] = spec[..., 65:] = 0
    self._template_ctrl = 0.62 * template.reshape(received.shape) + 0.19 * np.fft.irfft(spec, n=800)
    return result
