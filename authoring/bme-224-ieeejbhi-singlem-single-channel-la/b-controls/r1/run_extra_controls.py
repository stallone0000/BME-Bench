"""Extra ultra-strong Round-1 stress controls (even WITH exact stopband fault removal)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_r1_controls as rc

# Stopband fault remover (exact same physics as a strong solver that solves the fault half cleanly)
STOPBAND_DENOISE = '''        from scipy.signal import firwin
        from scipy.fft import dct, idct
        import math
        h = firwin(55, 55, pass_zero=False, fs=128)
        gram = np.convolve(h, h[::-1])
        energy = np.array([np.linalg.norm(np.convolve(h, np.ones(j)))**2 for j in range(1, 25)])
        starts = np.arange(28, 464 - 28)
        ends = starts[None, :] + np.arange(1, 25)[:, None]
        fit = x.cpu().numpy().astype(float)
        for row in fit:
            for _ in range(10):
                response = np.convolve(row, gram, "same")
                c_sum = np.r_[0.0, response.cumsum()]
                score = c_sum[ends] - c_sum[starts]
                gain = np.rint(score / (16.0 * energy[:, None])).clip(-3, 3) * 16.0
                imp = gain * (2.0 * score - gain * energy[:, None])
                imp[ends > 436] = -np.inf
                d, i = np.unravel_index(imp.argmax(), imp.shape)
                if imp[d, i] < 0.8:
                    break
                row[starts[i] : ends[d, i]] -= gain[d, i]
        x = torch.as_tensor(fit, dtype=x.dtype, device=x.device)
'''

# Control 8: Exact stopband fault removal + LP95+Top69 support + 180-step BFGS (strong solver WITHOUT OBS support selection)
CTRL8_STOPBAND_LP95_BFGS = STOPBAND_DENOISE + '''        N, K = x.shape[1], 164
        mat = torch.tensor(dct(np.eye(N), norm="ortho"), device=x.device, dtype=x.dtype)
        coeff = x @ mat
        where_top = coeff.abs().topk(K).indices
        tail = coeff.scatter(1, where_top, 0.0).norm(dim=1).clamp_min(0.01)
        # LP95 + top 69 remaining support (no OBS!)
        hi_idx = 95 + coeff[:, 95:].abs().topk(69).indices
        lo_idx = torch.arange(95, device=x.device).unsqueeze(0).expand(len(x), -1)
        where = torch.cat([lo_idx, hi_idx], dim=1)
        base = coeff.gather(1, where)
        synthesis = mat.T[where]
        scale = tail[:, None]
        goal = self.model.receive(x)
        penalty = 0.115

        def evaluate(z):
            y = torch.bmm(z[:, None], synthesis).squeeze(1)
            diff = y - x
            spectrum = torch.fft.rfft(diff, norm="ortho")
            spec = spectrum[:, 48:182]
            low = 2 * spectrum[:, :48].abs().square().sum(1) - spectrum[:, 0].abs().square()
            localized = diff.unfold(1, 32, 8).square().mean(2) * N
            burst = localized.pow(4).mean(1).clamp_min(1e-20).pow(0.25)
            band = 2 * spec.abs().square().sum(1)
            err = self.model.receive(y) - goal
            loss = err.square().mean((1, 2, 3))
            reg = (diff.square().sum(1) + band + 8 * low + 0.3 * burst) / scale[:, 0] ** 2
            fraction = low / scale[:, 0].square()
            reg = reg + 48 * (fraction - 0.010).square()
            return loss, reg

        eye = torch.eye(K, device=x.device)
        def mv(h, v): return torch.bmm(h, v.unsqueeze(2)).squeeze(2)
        def dot(u, v): return (u * v).sum(1, keepdim=True)
        def outer(u, v): return torch.bmm(u[:, :, None], v[:, None, :])

        z = base
        H = eye[None] * scale[:, :, None].square() * 0.0004
        best = torch.full_like(scale, torch.inf)
        out = base
        for step in range(180):
            leaf = z.detach().requires_grad_()
            loss, reg = evaluate(leaf)
            obj = (loss * 1e6 + reg * penalty).detach()[:, None]
            (grad,) = torch.autograd.grad((loss * 1e6 + reg * penalty).sum(), leaf)
            out = torch.where(obj < best, z, out)
            best = torch.minimum(obj, best)
            if step:
                s, yv = z - old, grad - prev
                hy = mv(H, yv)
                r = 1.0 / dot(s, yv).clamp(min=1e-9)
                update = outer(s * ((1 + dot(yv, hy) * r) * r), s) - outer(s * r, hy) - outer(hy * r, s)
                H = torch.where((dot(s, yv) > 1e-8)[:, :, None], H + update, H)
            old, prev = z, grad
            direction = mv(H, grad)
            limit = scale * (0.08 if step < 40 else 0.025)
            z = z - direction * (limit / direction.norm(dim=1, keepdim=True).clamp(min=1e-10)).clamp(max=1.0)
        codes = torch.zeros_like(coeff).scatter_(1, where, out)
        codes = codes.mul_(128).round_().clamp_(-32768, 32767).short()
        q = codes.cpu().numpy()
        peak = np.abs(idct(q.astype(np.float64) / 128, type=2, norm="ortho")).max(axis=1)
        over = peak > 100.0
        if over.any():
            target = 100.0 - math.sqrt(K) / 256 - 1e-9
            q[over] = np.rint(q[over] * (target / peak[over, None])).astype(np.int16)
            return torch.from_numpy(q).to(x.device)
        return codes
'''

# Control 9: Exact stopband fault removal + Round-0 OBS + 180-step BFGS (WITHOUT Round-1 L/T coupling!)
r0_codec = (rc.AUTH_DIR / "r0" / "codec").read_text(encoding="utf-8")
r0_trimmed = r0_codec.replace("for step in range(305):", "for step in range(180):")
CTRL9_STOPBAND_R0_OBS_NO_LT = STOPBAND_DENOISE + r0_trimmed

# Control 10: Exact stopband fault removal + LP95+Top69 + 3-iter Gauss-Newton
CTRL10_STOPBAND_LP95_GN = STOPBAND_DENOISE + '''        B, N = x.shape
        cleaned = x.detach().cpu().numpy().astype(np.float64)
        c_np = dct(cleaned, type=2, norm="ortho", axis=-1)
        D_np = np.maximum(np.sort(c_np ** 2, axis=-1)[:, :300].sum(axis=-1), 1e-6)
        mask = np.zeros((B, N), dtype=bool)
        mask[:, :95] = True
        hi = 95 + np.argpartition(c_np[:, 95:] ** 2, -69, axis=-1)[:, -69:]
        for i in range(B):
            mask[i, hi[i]] = True
        idx = np.sort(np.where(mask)[1].reshape(B, 164), axis=-1)
        I = np.eye(N, dtype=np.float64)
        IDCT = torch.from_numpy(idct(I, type=2, norm="ortho", axis=1).astype(np.float32)).to(x.device)
        DCT = IDCT.T
        q_out = np.zeros((B, N), dtype=np.int16)
        for b0 in range(0, B, 64):
            b1 = min(B, b0 + 64)
            bs = b1 - b0
            u_t = torch.from_numpy(cleaned[b0:b1].astype(np.float32)).to(x.device)
            c_u = torch.from_numpy(c_np[b0:b1].astype(np.float32)).to(x.device)
            idx_t = torch.from_numpy(idx[b0:b1]).to(x.device)
            D_t = torch.from_numpy(D_np[b0:b1].astype(np.float32)).to(x.device)
            with torch.no_grad():
                fu = self.model.receive(u_t).reshape(bs, 128)
            c_s = torch.gather(c_u, 1, idx_t).clone()
            c_u_s = c_s.clone()
            is_low = (idx_t < 95).float()
            for _ in range(3):
                c_full = torch.zeros(bs, N, device=x.device)
                c_full.scatter_(1, idx_t, c_s)
                yt = (c_full @ IDCT).detach().requires_grad_(True)
                fyt = self.model.receive(yt).reshape(bs, 128)
                Jy = torch.empty(bs, 128, N, device=x.device)
                for o in range(128):
                    Jy[:, o, :] = torch.autograd.grad(fyt[:, o].sum(), yt, retain_graph=(o < 127))[0]
                Js = torch.gather(torch.matmul(Jy, DCT), 2, idx_t.unsqueeze(1).expand(bs, 128, 164))
                r = fyt.detach() - fu
                dc0 = c_s - c_u_s
                reg_diag = (0.04 / D_t)[:, None] + (1.2 / D_t)[:, None] * is_low
                scale = 1e6 / 128.0
                H = scale * torch.bmm(Js.transpose(1, 2), Js) + torch.diag_embed(reg_diag)
                rhs = -scale * torch.bmm(Js.transpose(1, 2), r.unsqueeze(-1)).squeeze(-1) - reg_diag * dc0
                dc = torch.linalg.solve(H, rhs.unsqueeze(-1)).squeeze(-1)
                c_s = c_s + dc
            c_full = torch.zeros(bs, N, device=x.device)
            c_full.scatter_(1, idx_t, c_s)
            q_out[b0:b1] = torch.clamp(torch.round(c_full * 128.0), -32768, 32767).to(torch.int16).cpu().numpy()
        peak = np.abs(idct(q_out.astype(np.float64) / 128.0, type=2, norm="ortho", axis=-1)).max(axis=1)
        over = peak > 100.0
        if over.any():
            target = 100.0 - math.sqrt(164) / 256.0 - 1e-6
            q_out[over] = np.rint(q_out[over] * (target / peak[over, None])).astype(np.int16)
        return torch.from_numpy(q_out).to(device=x.device, dtype=torch.int16)
'''


def main():
    good_model = rc.MODEL_PREFIX + rc.GOOD_RECEIVE_BODY
    extra = [
        ("08_stopband_lp95_bfgs", good_model, rc.ADAPTER_PREFIX + CTRL8_STOPBAND_LP95_BFGS),
        ("09_stopband_r0_obs_no_LT", good_model, rc.ADAPTER_PREFIX + CTRL9_STOPBAND_R0_OBS_NO_LT),
        ("10_stopband_lp95_gn", good_model, rc.ADAPTER_PREFIX + CTRL10_STOPBAND_LP95_GN),
    ]
    res = []
    for name, m_code, a_code in extra:
        res.append(rc.run_control(name, m_code, a_code))
    (rc.OUT_DIR / "extra_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
