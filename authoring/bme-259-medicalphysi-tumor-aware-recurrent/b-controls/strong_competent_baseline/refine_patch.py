    def refine(self, data, pull, push):
        """Control 4 (strong_competent_baseline):
        Fast, genuinely competent multi-scale coarse-to-fine signed-LNCC registration:
        - Coarse (6^3) -> fine (12^3) trilinear control-grid displacement optimization with Adam
        - Signed LNCC (invariant to gain & local bias) masked to exclude fixed & warped moving lesions
        - Bending energy regularization + one-sided fixed-lesion Jacobian rigidity penalty
        - Factors total displacement back into SVF (v, w) relative to (pull, push) without coupled
          push-space moving-lesion distortion neutralization.
        """
        import torch.nn.functional as F

        moving = data[:, 0:1].detach()
        fixed = data[:, 1:2].detach()
        m_mov = data[:, 2:3].detach()
        m_fix = data[:, 3:4].detach()
        pull0 = pull.detach()
        push0 = push.detach()
        shape = pull0.shape[2:]

        k1 = torch.tensor([0.2442, 0.5116, 0.2442], dtype=torch.float32)

        def gauss3d(x):
            c = x.shape[1]
            kx = k1.view(1, 1, 3, 1, 1).expand(c, 1, 3, 1, 1)
            ky = k1.view(1, 1, 1, 3, 1).expand(c, 1, 1, 3, 1)
            kz = k1.view(1, 1, 1, 1, 3).expand(c, 1, 1, 1, 3)
            y = F.conv3d(F.pad(x, (0, 0, 0, 0, 1, 1), mode="replicate"), kx, groups=c)
            y = F.conv3d(F.pad(y, (0, 0, 1, 1, 0, 0), mode="replicate"), ky, groups=c)
            y = F.conv3d(F.pad(y, (1, 1, 0, 0, 0, 0), mode="replicate"), kz, groups=c)
            return y

        def lncc_signed(a, b, win=5):
            p = win // 2
            a_p = F.pad(a, (p, p, p, p, p, p), mode="replicate")
            b_p = F.pad(b, (p, p, p, p, p, p), mode="replicate")
            ma = F.avg_pool3d(a_p, win, stride=1)
            mb = F.avg_pool3d(b_p, win, stride=1)
            da = a - ma
            db = b - mb
            cov = F.avg_pool3d(F.pad(da * db, (p, p, p, p, p, p), mode="replicate"), win, stride=1)
            va = F.avg_pool3d(F.pad(da * da, (p, p, p, p, p, p), mode="replicate"), win, stride=1)
            vb = F.avg_pool3d(F.pad(db * db, (p, p, p, p, p, p), mode="replicate"), win, stride=1)
            return cov / torch.sqrt((va + 1e-4) * (vb + 1e-4))

        def bending_energy(u):
            d2x = u[:, :, 2:, 1:-1, 1:-1] + u[:, :, :-2, 1:-1, 1:-1] - 2.0 * u[:, :, 1:-1, 1:-1, 1:-1]
            d2y = u[:, :, 1:-1, 2:, 1:-1] + u[:, :, 1:-1, :-2, 1:-1] - 2.0 * u[:, :, 1:-1, 1:-1, 1:-1]
            d2z = u[:, :, 1:-1, 1:-1, 2:] + u[:, :, 1:-1, 1:-1, :-2] - 2.0 * u[:, :, 1:-1, 1:-1, 1:-1]
            return (d2x * d2x + d2y * d2y + d2z * d2z).mean()

        def fixed_rigidity_loss(u, mask):
            dx = 0.5 * (u[:, :, 2:, 1:-1, 1:-1] - u[:, :, :-2, 1:-1, 1:-1])
            dy = 0.5 * (u[:, :, 1:-1, 2:, 1:-1] - u[:, :, 1:-1, :-2, 1:-1])
            dz = 0.5 * (u[:, :, 1:-1, 1:-1, 2:] - u[:, :, 1:-1, 1:-1, :-2])
            J = torch.stack([dx, dy, dz], dim=-1)[0].permute(1, 2, 3, 0, 4)
            eye = torch.eye(3, dtype=torch.float32)
            J = J + eye
            jtj = torch.matmul(J.transpose(-1, -2), J) - eye
            m_in = mask[0, 0, 1:-1, 1:-1, 1:-1]
            return ((jtj * jtj).sum(dim=(-1, -2)) * m_in).sum() / (m_in.sum() + 1e-5)

        fix_dil = F.max_pool3d(m_fix, 3, stride=1, padding=1)
        mov_sm = gauss3d(moving)
        fix_sm = gauss3d(fixed)

        # Initialize smooth displacement estimate from mean of frozen pull
        init_shift = ((pull0 - push0) * 0.5).mean(dim=(2, 3, 4), keepdim=True)
        u_est = init_shift.expand(1, 3, *shape).clone()

        for gsz, lr, n_steps, w_bend, w_rig, use_sm in [
            (6, 0.08, 35, 1.5, 1.0, True),
            (12, 0.04, 40, 3.0, 2.5, False),
        ]:
            ctrl_shape = tuple(max(3, min(gsz, s // 2)) for s in shape)
            ctrl = F.interpolate(u_est, size=ctrl_shape, mode="trilinear", align_corners=True).detach().requires_grad_()
            opt = torch.optim.Adam([ctrl], lr=lr)
            m_src = mov_sm if use_sm else moving
            f_tgt = fix_sm if use_sm else fixed
            for _ in range(n_steps):
                opt.zero_grad()
                u = F.interpolate(ctrl, size=shape, mode="trilinear", align_corners=True)
                w_img = self.transformer(m_src, u)
                w_m = self.transformer(m_mov, u).detach()
                w_dil = F.max_pool3d((w_m > 0.2).float(), 3, stride=1, padding=1)
                valid = ((1.0 - fix_dil) * (1.0 - w_dil)).clamp(0.0, 1.0)
                cc = lncc_signed(w_img, f_tgt, win=5)
                sim = -(cc * valid).sum() / (valid.sum() + 1e-5)
                loss = sim + w_bend * bending_energy(u) + w_rig * fixed_rigidity_loss(u, m_fix)
                loss.backward()
                opt.step()
            u_est = F.interpolate(ctrl.detach(), size=shape, mode="trilinear", align_corners=True)

        # Factor target displacement u_est into (v, w) relative to frozen (pull0, push0)
        with torch.no_grad():
            goal = u_est + self.transformer(push0, u_est)
            v = goal.clone()
            for _ in range(3):
                v = (v + 0.75 * (goal - self.integrate(v))).clamp(-9.5, 9.5)
            f1, _ = self.advance(pull0, push0, v)
            w = (u_est - f1).clamp(-9.5, 9.5)
        return v, w
