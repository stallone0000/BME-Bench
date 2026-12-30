        # Improve count fidelity while keeping the cell readout exactly fixed.
        from panel import encode_panel, readout
        target = torch.tensor(p, dtype=torch.float32)
        z0 = encode_panel(self, target)
        h = torch.zeros_like(z0)
        avg, sq = 0., 0.
        with torch.enable_grad():
            for _ in range(5):
                h.requires_grad_()
                q = readout(self, z0+h)[1]
                obj = ((q.sqrt()-target.sqrt()).square()).sum()
                g = torch.autograd.grad(obj,h)[0]
                g -= g.mean(1, keepdim=True)
                avg = .65*avg+.35*g
                sq = .85*sq+.15*g.square()
                h = h.detach()*.94 - .029*avg/(sq.sqrt()+.00008)
                h -= h.mean(1, keepdim=True)
                h /= (h.square().mean((1,2),keepdim=True).sqrt()/.245).clamp_min(1)
        return p,h.numpy()
