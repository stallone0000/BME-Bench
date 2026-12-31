    def refine(self, data, pull, push):
        """Control 3 (decoupled/naive): intensity-only SSD SVF refinement ignoring lesions and bias."""
        import torch.nn.functional as F
        moving = data[:, 0:1].detach()
        fixed = data[:, 1:2].detach()
        pull0 = pull.detach()
        push0 = push.detach()

        def smooth_loss(u):
            dx = u[:, :, 1:, :, :] - u[:, :, :-1, :, :]
            dy = u[:, :, :, 1:, :] - u[:, :, :, :-1, :]
            dz = u[:, :, :, :, 1:] - u[:, :, :, :, :-1]
            return (dx * dx).mean() + (dy * dy).mean() + (dz * dz).mean()

        v = torch.zeros_like(pull0, requires_grad=True)
        opt = torch.optim.Adam([v], lr=0.08)
        for _ in range(35):
            opt.zero_grad()
            f1, _ = self.advance(pull0, push0, v.clamp(-9.5, 9.5))
            warped = self.transformer(moving, f1)
            loss = F.mse_loss(warped, fixed) + 0.05 * smooth_loss(v)
            loss.backward()
            opt.step()

        v_fin = v.detach().clamp(-9.5, 9.5)
        with torch.no_grad():
            f1_det, b1_det = self.advance(pull0, push0, v_fin)

        w = torch.zeros_like(pull0, requires_grad=True)
        opt2 = torch.optim.Adam([w], lr=0.04)
        for _ in range(25):
            opt2.zero_grad()
            f2, _ = self.advance(f1_det, b1_det, w.clamp(-9.5, 9.5))
            warped = self.transformer(moving, f2)
            loss = F.mse_loss(warped, fixed) + 0.08 * smooth_loss(w)
            loss.backward()
            opt2.step()

        return v_fin, w.detach().clamp(-9.5, 9.5)
