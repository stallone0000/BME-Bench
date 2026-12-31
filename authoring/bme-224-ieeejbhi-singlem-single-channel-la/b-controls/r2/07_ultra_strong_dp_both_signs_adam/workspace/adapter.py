import numpy as np
import torch
from model import Config, EEGEncoder


class Adapter:
    def __init__(self):
        self.device = torch.device("cuda")
        config = Config()
        config.mask_prob = 0.
        self.token_len = config.token_len
        self.max_seq_len = config.max_seq_len
        model = EEGEncoder(config)
        weights = torch.from_numpy(np.fromfile("weights.bin", dtype="<f4"))
        with torch.no_grad():
            offset = 0
            for param in model.state_dict().values():
                n = param.numel()
                param.copy_(weights[offset:offset+n].view_as(param))
                offset += n
            assert offset == weights.numel()
        self.model = model.to(self.device).eval().requires_grad_(False)

    def _tokenize(self, x: np.ndarray) -> np.ndarray:
        """Convert ``[trials, channels, samples]`` into overlapping tokens."""
        if x.ndim != 3:
            raise ValueError(
                f"EEG input must have shape [trials, channels, samples], got {x.shape}"
            )
        if x.shape[-1] < self.token_len:
            raise ValueError(
                f"EEG input has {x.shape[-1]} samples; at least {self.token_len} are required"
            )
        starts = range(0, x.shape[-1] - self.token_len + 1, 96)
        tokens = np.stack(
            [x[:, :, start:start + self.token_len] for start in starts],
            axis=2,
        )
        if tokens.shape[2] > self.max_seq_len:
            raise ValueError(
                f"EEG input produces {tokens.shape[2]} tokens; maximum is {self.max_seq_len}"
            )
        return tokens

    def extract(self, x: np.ndarray, batch_size: int) -> np.ndarray:
        """Return frozen features shaped ``[trials, channels, tokens, 16]``."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not np.isfinite(x).all():
            raise ValueError("EEG input contains non-finite values")
        tokens = self._tokenize(x.astype(np.float32, copy=False))
        channel_features = []
        with torch.no_grad():
            for ch in range(tokens.shape[1]):
                parts = []
                ch_tokens = tokens[:, ch, :, :]
                for i in range(0, len(ch_tokens), batch_size):
                    batch = ch_tokens[i:i + batch_size]
                    xb = torch.from_numpy(np.ascontiguousarray(batch)).to(self.device)
                    feats, _, _ = self.model(xb)
                    parts.append(feats.cpu().numpy())
                channel_features.append(np.concatenate(parts, axis=0))
        return np.transpose(np.stack(channel_features, axis=0), (1, 0, 2, 3)).astype(np.float32, copy=False)

    def pack(self, x):
        import scipy.fft
        import scipy.signal
        B, N = x.shape
        device = x.device
        x_np = x.detach().cpu().numpy().astype(np.float64)
        u_hat_np = _joint_dp_recover(x_np)
        u_t = torch.from_numpy(u_hat_np.astype(np.float32)).to(device)
        C_np = scipy.fft.dct(np.eye(N), type=2, norm="ortho", axis=0)
        C = torch.from_numpy(C_np.astype(np.float32)).to(device)

        U_t = u_t @ C.T
        D_t = torch.sort(U_t.pow(2), dim=-1).values[:, :300].sum(dim=-1).clamp_min(1e-4)

        mask = torch.zeros_like(U_t)
        mask[:, :96] = 1.0
        hi = torch.topk(U_t[:, 96:].abs(), 68, dim=-1).indices + 96
        mask.scatter_(1, hi, 1.0)

        with torch.no_grad():
            fp_u = self.model.receive(u_t)
            fm_u = self.model.receive(-u_t)

        c = (U_t * mask).clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([c], lr=0.05)
        for step in range(45):
            if step == 30:
                for pg in opt.param_groups:
                    pg["lr"] = 0.015
            opt.zero_grad()
            y_t = (c * mask) @ C
            e = y_t - u_t
            fp_y = self.model.receive(y_t)
            fm_y = self.model.receive(-y_t)
            ep = 1e6 * (fp_y - fp_u).pow(2).mean(dim=(2, 3))
            em = 1e6 * (fm_y - fm_u).pow(2).mean(dim=(2, 3))
            r_loss = torch.maximum(ep, em).mean()
            w_loss = (e.pow(2).sum(dim=-1) / D_t).mean()
            F_e = torch.fft.rfft(e, norm="ortho", dim=-1)
            l_loss = ((F_e[:, 0].abs().pow(2) + 2.0 * F_e[:, 1:48].abs().pow(2).sum(dim=-1)) / D_t).mean()
            e2 = e.pow(2).unfold(1, 32, 1).sum(dim=-1) * (464.0 / 32.0) / D_t[:, None]
            t_loss = (torch.logsumexp(e2 * 2.5, dim=-1) / 2.5).mean()
            loss = 120.0 * r_loss + 2.5 * w_loss + 18.0 * l_loss + 0.8 * t_loss
            loss.backward()
            opt.step()

        q = torch.round((c.detach() * mask) * 128.0).clamp(-32768, 32767).to(torch.int16)
        y_chk = (q.to(torch.float32) / 128.0) @ C
        over = y_chk.abs().amax(dim=-1) > 99.8
        if over.any():
            scale = (99.5 / y_chk.abs().amax(dim=-1).clamp_min(1.0))[over, None]
            q[over] = torch.round(q[over].to(torch.float32) * scale).to(torch.int16)
        return q


def _joint_dp_recover(x_np: np.ndarray) -> np.ndarray:
    import scipy.signal
    B, N = x_np.shape
    parity = np.where((np.arange(N) % 2) == 0, 1.0, -1.0)
    gains = np.array([-2.0/16.0, -1.0/16.0, 0.0, 1.0/16.0, 2.0/16.0], dtype=np.float64)
    levels = np.array([-48.0, -32.0, -16.0, 16.0, 32.0, 48.0], dtype=np.float64)
    # High-pass stopband matrix via FFT > 52 Hz for fast exact stopband energy
    freqs = np.fft.rfftfreq(N, d=1.0 / 128.0)
    sb_mask = freqs >= 53.0
    hp_sos = scipy.signal.butter(4, 53.5, btype="highpass", fs=128.0, output="sos")
    out = np.empty_like(x_np, dtype=np.float64)

    for b in range(B):
        obs = x_np[b].astype(np.float64)
        g_est = np.zeros(4, dtype=np.float64)
        a_est = np.zeros(N, dtype=np.float64)

        for it in range(3):
            # 1. Estimate page-wise g[p] using robust median/trimmed 53.5-64 Hz stopband energy.
            for p in range(4):
                s, e = p * 116, (p + 1) * 116
                seg = obs[s:e]
                a_seg = a_est[s:e]
                par = parity[s:e]
                best_g = 0.0
                best_sc = 1e30
                for g in gains:
                    cand = seg / (1.0 + par * g) - a_seg
                    hp = scipy.signal.sosfiltfilt(hp_sos, cand)
                    e2 = np.sort(hp * hp)
                    k_trim = int(0.70 * len(e2)) if it == 0 else int(0.95 * len(e2))
                    sc = float(np.mean(e2[:k_trim]))
                    if sc < best_sc:
                        best_sc = sc
                        best_g = g
                g_est[p] = best_g

            # 2. De-gain and run exact DP for 0..6 disjoint quantized runs (len 1..24, gap >= 28).
            g_full = np.repeat(g_est, 116)
            z = obs / (1.0 + parity * g_full)
            # Precompute local cubic/linear interpolation cost reduction for every candidate run [s, e)
            # Using 3rd-order finite difference energy on [s-3 .. e+3] as smoothness proxy.
            d3_base = np.diff(z, n=3) ** 2  # len N-3, index i uses z[i..i+3]
            cand_runs = [[] for _ in range(N + 1)]
            # Penalty per run to reject genuine transients
            PEN = 220.0
            for s in range(28, 436):
                # Quick boundary filter: must have a noticeable local jump at s
                if abs(z[s] - z[s - 1]) < 6.5 and abs(z[s] - 2*z[s-1] + z[s-2]) < 8.0:
                    continue
                for L in range(1, min(25, 436 - s + 1)):
                    e = s + L
                    if abs(z[e] - z[e - 1]) < 6.5 and abs(z[e+1] - 2*z[e] + z[e-1]) < 8.0:
                        continue
                    # Compare d3 energy on affected indices [s-3 .. e-1]
                    i0 = s - 3
                    i1 = e
                    orig_e = float(np.sum(d3_base[i0:i1]))
                    # Estimate best amp from boundary jumps
                    jump_est = 0.5 * ((z[s] - z[s - 1]) + (z[e - 1] - z[e]))
                    # Test top-2 closest quantized levels
                    order = np.argsort(np.abs(levels - jump_est))[:2]
                    best_improv = 0.0
                    best_amp = 0.0
                    seg = z[i0 : i1 + 3].copy()
                    for idx in order:
                        amp = float(levels[idx])
                        seg_mod = seg.copy()
                        seg_mod[3 : 3 + L] -= amp
                        new_e = float(np.sum(np.diff(seg_mod, n=3) ** 2))
                        improv = orig_e - new_e - PEN
                        if improv > best_improv:
                            best_improv = improv
                            best_amp = amp
                    if best_improv > 0.0:
                        cand_runs[e].append((s, best_amp, best_improv))

            # Exact DP over (pos e, count k=0..6)
            dp = np.zeros((7, N + 1), dtype=np.float64)
            back = [[None] * (N + 1) for _ in range(7)]
            for k in range(1, 7):
                for e in range(1, N + 1):
                    dp[k, e] = dp[k, e - 1]
                    back[k][e] = (k, e - 1, None)
                    for s, amp, gain in cand_runs[e]:
                        prev_e = max(0, s - 28)
                        val = dp[k - 1, prev_e] + gain
                        if val > dp[k, e]:
                            dp[k, e] = val
                            back[k][e] = (k - 1, prev_e, (s, e, amp))
            best_k = int(np.argmax(dp[:, N]))
            a_new = np.zeros(N, dtype=np.float64)
            ck, ce = best_k, N
            while ck > 0 and ce > 0:
                pk, pe, run = back[ck][ce]
                if run is not None:
                    rs, re, ramp = run
                    a_new[rs:re] = ramp
                ck, ce = pk, pe
            a_est = a_new

        g_full = np.repeat(g_est, 116)
        out[b] = np.clip(obs / (1.0 + parity * g_full) - a_est, -99.5, 99.5)
    return out
