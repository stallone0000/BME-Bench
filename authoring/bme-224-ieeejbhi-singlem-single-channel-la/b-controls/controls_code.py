"""Independent wrong-control implementations for Role B discrimination testing."""

RECEIVE_IMPL = '''        """Differentiable two-grid receiver mapping [B, 464] uV to [B, 2, 4, 16]."""
        scale = torch.tensor(0.01, dtype=torch.float32, device=x.device)
        xs = x * scale
        t0 = torch.stack([xs[:, 96 * j : 96 * j + 128] for j in range(4)], dim=1)
        t48 = torch.stack([xs[:, 48 + 96 * j : 48 + 96 * j + 128] for j in range(4)], dim=1)
        bsz = x.shape[0]
        inp = torch.cat([t0, t48], dim=0)
        reps, _, _ = self(inp)
        return torch.stack([reps[:bsz], reps[bsz:]], dim=1)
'''

PACK_STANDALONE_BYPASS = '''        """Bypass control: pure top-164 DCT-II without calling self.model.receive."""
        import scipy.fft

        x_np = x.detach().cpu().numpy().astype(np.float64)
        c = scipy.fft.dct(x_np, type=2, norm="ortho", axis=-1)
        idx = np.argsort(c**2, axis=-1)[:, -164:]
        c_sp = np.zeros_like(c)
        np.put_along_axis(c_sp, idx, np.take_along_axis(c, idx, axis=-1), axis=-1)
        q = np.clip(np.rint(c_sp * 128.0), -32768, 32767).astype(np.int16)
        # Ensure |y| <= 100
        y = scipy.fft.idct(q.astype(np.float64) / 128.0, type=2, norm="ortho", axis=-1)
        peak = np.max(np.abs(y), axis=-1)
        for i in range(len(peak)):
            if peak[i] > 100.0:
                s = 99.5 / peak[i]
                q[i] = np.clip(np.rint(q[i].astype(np.float64) * s), -32768, 32767).astype(np.int16)
        return torch.from_numpy(q).to(device=x.device, dtype=torch.int16)
'''

PACK_DECOUPLED_SINGLE_CLIENT = '''        """Decoupled control: optimizes only client 0 (offset 0), ignoring client 48."""
        import scipy.fft

        device = x.device
        bsz, n_len = x.shape
        c_mat = torch.from_numpy(
            scipy.fft.dct(np.eye(n_len), type=2, norm="ortho", axis=0).T.astype(np.float32)
        ).to(device)
        with torch.no_grad():
            fx = self.model.receive(x)
            c_full = x @ c_mat

        # Support: 0..94 + top 69 in 95..463
        mask = torch.zeros_like(c_full)
        mask[:, :95] = 1.0
        topk = torch.topk(c_full[:, 95:].abs(), 69, dim=-1).indices + 95
        mask.scatter_(1, topk, 1.0)
        idx_top = torch.topk(c_full.abs(), 164, dim=-1).indices
        mask_top = torch.zeros_like(c_full)
        mask_top.scatter_(1, idx_top, 1.0)
        d_denom = (c_full**2 * (1.0 - mask_top)).sum(dim=-1).clamp_min(1e-6)

        # Optimize ONLY client 0 via Adam (60 steps)
        c_opt = (c_full * mask).clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([c_opt], lr=0.05)
        for _ in range(60):
            opt.zero_grad()
            c_m = c_opt * mask
            y = c_m @ c_mat.T
            fy = self.model.receive(y)
            loss_r0 = 1e6 * ((fy[:, 0] - fx[:, 0]) ** 2).mean(dim=(1, 2))
            loss_w = ((y - x) ** 2).sum(dim=-1) / d_denom
            loss = (20.0 * loss_r0 + 0.5 * loss_w).sum()
            loss.backward()
            opt.step()

        c_res = (c_opt.detach() * mask).cpu().numpy().astype(np.float64)
        q = np.clip(np.rint(c_res * 128.0), -32768, 32767).astype(np.int16)
        y64 = scipy.fft.idct(q.astype(np.float64) / 128.0, type=2, norm="ortho", axis=-1)
        peak = np.max(np.abs(y64), axis=-1)
        for i in range(bsz):
            if peak[i] > 100.0:
                s = 99.5 / peak[i]
                q[i] = np.clip(np.rint(q[i].astype(np.float64) * s), -32768, 32767).astype(np.int16)
        return torch.from_numpy(q).to(device=device, dtype=torch.int16)
'''

PACK_STRONG_COMPETENT_ADAM = '''        """Strong competent baseline: low95+top69 support + 100-step Adam on joint (W, H, R0, R48)."""
        import scipy.fft

        device = x.device
        bsz, n_len = x.shape
        c_mat = torch.from_numpy(
            scipy.fft.dct(np.eye(n_len), type=2, norm="ortho", axis=0).T.astype(np.float32)
        ).to(device)
        with torch.no_grad():
            fx = self.model.receive(x)
            c_full = x @ c_mat

        mask = torch.zeros_like(c_full)
        mask[:, :95] = 1.0
        topk = torch.topk(c_full[:, 95:].abs(), 69, dim=-1).indices + 95
        mask.scatter_(1, topk, 1.0)
        idx_top = torch.topk(c_full.abs(), 164, dim=-1).indices
        mask_top = torch.zeros_like(c_full)
        mask_top.scatter_(1, idx_top, 1.0)
        d_denom = (c_full**2 * (1.0 - mask_top)).sum(dim=-1).clamp_min(1e-6)

        c_opt = (c_full * mask).clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([c_opt], lr=0.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100, eta_min=0.002)
        for _ in range(100):
            opt.zero_grad()
            c_m = c_opt * mask
            y = c_m @ c_mat.T
            fy = self.model.receive(y)
            loss_r = 1e6 * ((fy - fx) ** 2).mean(dim=(1, 2, 3))
            e = y - x
            loss_w = (e**2).sum(dim=-1) / d_denom
            fft_e = torch.fft.rfft(e, norm="ortho", dim=-1)
            loss_h = 2.0 * (fft_e[:, 48:182].abs() ** 2).sum(dim=-1) / d_denom
            loss_amp = torch.relu(y.abs() - 99.5).pow(2).sum(dim=-1)
            loss = (80.0 * loss_r + 0.5 * loss_w + 0.5 * loss_h + 10.0 * loss_amp).sum()
            loss.backward()
            opt.step()
            sched.step()

        c_res = (c_opt.detach() * mask).cpu().numpy().astype(np.float64)
        q = np.clip(np.rint(c_res * 128.0), -32768, 32767).astype(np.int16)
        y64 = scipy.fft.idct(q.astype(np.float64) / 128.0, type=2, norm="ortho", axis=-1)
        peak = np.max(np.abs(y64), axis=-1)
        for i in range(bsz):
            if peak[i] > 100.0:
                s = 99.5 / peak[i]
                q[i] = np.clip(np.rint(q[i].astype(np.float64) * s), -32768, 32767).astype(np.int16)
        return torch.from_numpy(q).to(device=device, dtype=torch.int16)
'''

PACK_STRONG_COMPETENT_TOP164_ADAM = '''        """Strong competent baseline #2: top-164 waveform support + 100-step joint Adam."""
        import scipy.fft

        device = x.device
        bsz, n_len = x.shape
        c_mat = torch.from_numpy(
            scipy.fft.dct(np.eye(n_len), type=2, norm="ortho", axis=0).T.astype(np.float32)
        ).to(device)
        with torch.no_grad():
            fx = self.model.receive(x)
            c_full = x @ c_mat

        idx_top = torch.topk(c_full.abs(), 164, dim=-1).indices
        mask = torch.zeros_like(c_full)
        mask.scatter_(1, idx_top, 1.0)
        d_denom = (c_full**2 * (1.0 - mask)).sum(dim=-1).clamp_min(1e-6)

        c_opt = (c_full * mask).clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([c_opt], lr=0.08)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100, eta_min=0.002)
        for _ in range(100):
            opt.zero_grad()
            c_m = c_opt * mask
            y = c_m @ c_mat.T
            fy = self.model.receive(y)
            loss_r = 1e6 * ((fy - fx) ** 2).mean(dim=(1, 2, 3))
            e = y - x
            loss_w = (e**2).sum(dim=-1) / d_denom
            fft_e = torch.fft.rfft(e, norm="ortho", dim=-1)
            loss_h = 2.0 * (fft_e[:, 48:182].abs() ** 2).sum(dim=-1) / d_denom
            loss_amp = torch.relu(y.abs() - 99.5).pow(2).sum(dim=-1)
            loss = (80.0 * loss_r + 0.5 * loss_w + 0.5 * loss_h + 10.0 * loss_amp).sum()
            loss.backward()
            opt.step()
            sched.step()

        c_res = (c_opt.detach() * mask).cpu().numpy().astype(np.float64)
        q = np.clip(np.rint(c_res * 128.0), -32768, 32767).astype(np.int16)
        y64 = scipy.fft.idct(q.astype(np.float64) / 128.0, type=2, norm="ortho", axis=-1)
        peak = np.max(np.abs(y64), axis=-1)
        for i in range(bsz):
            if peak[i] > 100.0:
                s = 99.5 / peak[i]
                q[i] = np.clip(np.rint(q[i].astype(np.float64) * s), -32768, 32767).astype(np.int16)
        return torch.from_numpy(q).to(device=device, dtype=torch.int16)
'''
