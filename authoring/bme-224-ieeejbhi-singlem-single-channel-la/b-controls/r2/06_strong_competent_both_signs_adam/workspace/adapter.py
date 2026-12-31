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
        B, N = x.shape
        device = x.device
        u_hat_np = _estimate_clean_traces(x.detach().cpu().numpy())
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
        opt = torch.optim.Adam([c], lr=0.045)
        for _step in range(45):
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
            loss = 90.0 * r_loss + 2.5 * w_loss + 15.0 * l_loss + 0.8 * t_loss
            loss.backward()
            opt.step()

        q = torch.round((c.detach() * mask) * 128.0).clamp(-32768, 32767).to(torch.int16)
        y_chk = (q.to(torch.float32) / 128.0) @ C
        over = y_chk.abs().amax(dim=-1) > 99.8
        if over.any():
            scale = (99.5 / y_chk.abs().amax(dim=-1).clamp_min(1.0))[over, None]
            q[over] = torch.round(q[over].to(torch.float32) * scale).to(torch.int16)
        return q

def _estimate_clean_traces(x_np: np.ndarray) -> np.ndarray:
    import scipy.signal
    B, N = x_np.shape
    parity = np.where((np.arange(N) % 2) == 0, 1.0, -1.0)
    gains = np.array([-2.0/16.0, -1.0/16.0, 0.0, 1.0/16.0, 2.0/16.0], dtype=np.float64)
    levels = np.array([-48.0, -32.0, -16.0, 16.0, 32.0, 48.0], dtype=np.float64)
    hp_sos = scipy.signal.butter(4, 53.0, btype="highpass", fs=128.0, output="sos")
    out = np.empty_like(x_np, dtype=np.float64)

    for b in range(B):
        obs = x_np[b].astype(np.float64)
        g_est = np.zeros(4, dtype=np.float64)
        a_est = np.zeros(N, dtype=np.float64)

        for _it in range(2):
            # Step 1: Estimate page-wise lane gain minimizing robust 53-64 Hz stopband energy.
            for p in range(4):
                s, e = p * 116, (p + 1) * 116
                seg = obs[s:e]
                a_seg = a_est[s:e]
                par = parity[s:e]
                best_g = 0.0
                best_score = 1e30
                for g in gains:
                    cand = seg / (1.0 + par * g) - a_seg
                    hp = scipy.signal.sosfiltfilt(hp_sos, cand)
                    # Trimmed energy to reduce sensitivity to unremoved offset steps.
                    e_hp = np.sort(hp * hp)
                    sc = float(np.mean(e_hp[: int(0.82 * len(e_hp))]))
                    if sc < best_score:
                        best_score = sc
                        best_g = g
                g_est[p] = best_g

            # Step 2: De-gain and detect quantized register offset runs (28..436, len 1..24, gap >= 28).
            g_full = np.repeat(g_est, 116)
            z = obs / (1.0 + parity * g_full)
            a_new = np.zeros(N, dtype=np.float64)
            z_work = z.copy()
            used = []
            for _run in range(6):
                best_gain = 0.0
                best_cand = None
                # Score candidate runs where local diff jump exceeds 10 uV.
                d1 = np.abs(np.diff(z_work))
                cand_starts = np.where(d1[27:436] > 9.0)[0] + 28
                for s in cand_starts:
                    for L in range(1, 25):
                        e = s + L
                        if e > 436:
                            break
                        if any(not (e + 28 <= rs or re + 28 <= s) for rs, re in used):
                            continue
                        # Linear baseline across [s-2..s-1] and [e..e+1]
                        left_val = 0.5 * (z_work[s - 1] + z_work[s - 2])
                        right_val = 0.5 * (z_work[e] + z_work[e + 1])
                        base = np.linspace(left_val, right_val, L + 2)[1:-1]
                        mean_res = float(np.mean(z_work[s:e] - base))
                        amp = float(levels[np.argmin(np.abs(levels - mean_res))])
                        if abs(mean_res - amp) > 7.0:
                            continue
                        # Compare second-difference smoothness before vs after removing amp.
                        w0 = max(0, s - 3)
                        w1 = min(N, e + 3)
                        seg_before = z_work[w0:w1]
                        seg_after = seg_before.copy()
                        seg_after[s - w0 : e - w0] -= amp
                        cost_before = float(np.sum(np.diff(seg_before, n=2) ** 2))
                        cost_after = float(np.sum(np.diff(seg_after, n=2) ** 2))
                        improv = cost_before - cost_after
                        if improv > best_gain and improv > 180.0:
                            best_gain = improv
                            best_cand = (s, e, amp)
                if best_cand is None:
                    break
                s, e, amp = best_cand
                used.append((s, e))
                a_new[s:e] = amp
                z_work[s:e] -= amp
            a_est = a_new

        g_full = np.repeat(g_est, 116)
        u_hat = obs / (1.0 + parity * g_full) - a_est
        out[b] = np.clip(u_hat, -99.5, 99.5)
    return out
