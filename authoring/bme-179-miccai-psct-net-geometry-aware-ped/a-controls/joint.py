import torch
from torch import nn
from torch.autograd import Function


class DRRBackProject(Function):
    @staticmethod
    def forward(ctx, projection, camera):
        ctx.camera = camera
        length = camera(projection.new_ones((1, camera.n, camera.n, camera.n)))
        inv = torch.where(length > 1e-3, length.reciprocal(), 0.0)
        ctx.save_for_backward(inv)
        return camera.adjoint(projection * inv)

    @staticmethod
    def backward(ctx, grad_volume):
        return ctx.camera(grad_volume) * ctx.saved_tensors[0], None


class Backprojector(nn.Module):
    def __init__(self, camera):
        super().__init__()
        self.camera = camera

    def backproj(self, xray, view):
        z = torch.zeros_like(xray)
        pair = torch.stack((xray, z) if view == 0 else (z, xray), 1)
        return DRRBackProject.apply(pair, self.camera)

    def forward(self, xray_1, xray_2):
        vol_in_1 = self.backproj(xray_1, 0)
        vol_in_2 = self.backproj(xray_2, 1)
        bp_vol = (vol_in_1 + vol_in_2) / 2
        return bp_vol

    def refine(self, prior, data, valid, atlas, modes, sigma):
        cam = self.camera
        base = cam(atlas[None])[0]
        design = cam(modes)
        # Start with a global exposure correction from fused tissue measurements.
        region = atlas > 0.3
        obs = prior[0, region].sum()
        est = self((base * valid)[:1], (base * valid)[1:])[0, region].sum()
        gain = (obs / est * 1.16).clamp(0.87, 1.1)
        states = [Frame(base[v], data[v], valid[v], gain, sigma) for v in range(2)]
        weights = atlas.new_zeros(len(modes))
        # Contiguous support hypotheses, one bank per suture.
        i = torch.arange(14, device=data.device)
        spans = torch.stack(
            [((i >= j) & (i < j + l)).float() for l in range(6, 13) for j in range(15 - l)]
        )
        blocks = torch.arange(350, device=data.device).view(25, 14) + 28
        row = blocks[:, :, None]
        col = blocks[:, None, :]
        eye = torch.eye(14, device=data.device)
        diff = eye.diff(dim=0)
        for step in range(17):
            cols = len(weights)
            H = atlas.new_zeros((cols + 2 * states[0].size,) * 2)
            rhs = H[0].clone()
            for v, state in enumerate(states):
                state.add_system(design[:, v], weights, H, rhs, cols + v * state.size, step)
            noise = sigma**2
            # Smooth ridge followed by reweighted TV on individual seams.
            H.diagonal()[:28] += noise / 0.85**2
            rhs[:28] -= noise / 0.85**2 * weights[:28]
            z = weights[blocks]
            if step < 10:
                tv = noise * 2.6 / torch.sqrt(z.diff(dim=1).square() + 0.075**2)
                reg = (diff.T * tv[:, None, :]) @ diff + eye[None] * noise / 0.215**2
                H[row, col] += reg
                rhs[blocks] += noise * 0.067 / 0.215**2 - (reg @ z.unsqueeze(-1)).squeeze(-1)
            else:
                if step == 10:
                    # Combine adjacent tracks for interval recovery. Select
                    # lateral location by the fitted density within this arc.
                    combined = z.view(5, 5, 14).sum(1)
                    dot = combined @ spans.T
                    width = spans.sum(1)
                    level = (dot / width).clamp(0.52, 0.76)
                    cost = level * (width * level - 2 * dot)
                    val, idx = cost.min(1)
                    support = spans[idx] * (val < 0)[:, None]
                    scores = (z.view(5, 5, 14) * support[:, None, :]).sum(2)
                    location = torch.nn.functional.one_hot(scores.argmax(1), 5)
                    best = (location[:, :, None] * support[:, None, :]).view(25, 14)
                reg = (
                    eye[None]
                    - best[:, :, None] * best[:, None, :] / best.sum(1).clamp_min(1)[:, None, None]
                ) * (noise / 0.012**2)
                reg += eye[None] * (noise / 0.255**2)
                H[row, col] += reg
                rhs[blocks] += (reg @ (0.64 * best - z).unsqueeze(-1)).squeeze(-1)
            delta = torch.linalg.solve_ex(H, rhs)[0]
            weights.add_(delta[:cols])
            weights[:28].clamp_(-2.0, 2.0)
            weights[28:].clamp_(0, 0.76)
            for state, update in zip(states, delta[cols:].chunk(2)):
                state.update(update)
        weights[blocks] = (
            best
            * ((weights[blocks] * best).sum(1) / best.sum(1).clamp_min(1)).clamp(0.52, 0.76)[
                :, None
            ]
        )
        return (atlas + (weights @ modes.flatten(1)).view_as(atlas)).clamp_(0, 1)


def move(x, r, c):
    return torch.nn.functional.pad(x, (c, -c, r, -r))


class Frame:
    def __init__(self, base, y, valid, gain, sigma):
        self.base, self.y, self.mask, self.sigma = base, y, valid, sigma
        d = len(y)
        self.d = d
        self.size = 5 + 2 * d
        self.x = y.new_zeros(self.size)
        self.x[0], self.x[1], self.x[2] = gain, 0.017, 0.31
        self.shift = (0, 0)
        self.signs = (1, 1)
        self.candidates = [
            (a, b) for a in range(-5, 6) for b in range(-5, 6) if max(abs(a), abs(b)) >= 3
        ]
        eye = torch.eye(d, device=y.device)
        self.bias = torch.cat(
            (eye[:, :, None].expand(-1, -1, d), eye[:, None, :].expand(-1, d, -1))
        )
        self.penalty = y.new_full((self.size,), (sigma / 0.32) ** 2)
        self.penalty[:5] = y.new_tensor(
            [sigma / 0.045, sigma / 0.009, sigma / 0.1, sigma / 0.5, sigma / 0.5]
        ).square()
        self.center = torch.zeros_like(self.x)
        self.center[:3] = y.new_tensor([1.0, 0.017, 0.31])

    def update(self, delta):
        self.x += delta
        self.x[0].clamp_(0.89, 1.11)
        self.x[1].clamp_(0.004, 0.04)
        self.x[2].clamp_(0.17, 0.49)
        self.x[3:5].clamp_(-0.8, 0.8)
        self.signs = tuple(1 if t >= 0 else -1 for t in self.x[3:5].tolist())

    def primary(self, x):
        r, c = self.signs
        z = x.lerp(move(x, r, 0), self.x[3].abs())
        return z.lerp(move(z, 0, c), self.x[4].abs())

    def ghost(self, x):
        return move(x, *self.shift)

    def add_system(self, B, w, H, rhs, start, step):
        d = self.d
        gain, k, mix, ar, ac = self.x[:5]
        p = self.base + (w @ B.flatten(1)).view(d, d)
        f = (1 + k * p).reciprocal()
        q = gain * p * f
        obs = self.y - self.x[5 : 5 + d, None] - self.x[None, 5 + d :]
        if step in (0, 3, 8):
            padded = torch.nn.functional.pad(q, (5, 5, 5, 5))
            bank = padded.unfold(0, d, 1).unfold(1, d, 1).reshape(121, d, d)
            ids = [(5 - r) * 11 + 5 - c for r, c in self.candidates]
            trials = bank[ids]
            if step == 0:
                # Joint initial search over both exposures with gains profiled out.
                offsets = [(i * 0.49, j * 0.49) for i in (-1, 0, 1) for j in (-1, 0, 1)]
                prim = []
                for a, b in offsets:
                    t = q.lerp(move(q, 1 if a > 0 else -1, 0), abs(a))
                    prim.append(t.lerp(move(t, 0, 1 if b > 0 else -1), abs(b)))
                stack = torch.stack(prim)
                # Remove broad stripe components from the detector for matching.
                base = 0.69 * q + 0.31 * trials.mean(0)
                e0 = (obs - base).clamp(-2, 2) * self.mask
                target = (
                    obs
                    - 0.8 * e0.sum(0) / (self.mask.sum(0) + 2)
                    - 0.8 * e0.sum(1)[:, None] / (self.mask.sum(1)[:, None] + 2)
                )
                bank = torch.cat((stack, trials)).flatten(1)
                y = target.clamp(-0.5, 19).flatten()
                masks = self.mask.flatten()
                mat = (bank * masks) @ bank.T
                beta = bank @ (masks * y)
                ab = mat[:9, 9:]
                aa, bb = mat.diagonal()[:9, None], mat.diagonal()[None, 9:]
                ay, by = beta[:9, None], beta[None, 9:]
                det = aa * bb - ab.square()
                a = ((ay * bb - by * ab) / det).clamp(0.4, 0.95)
                b = ((by * aa - ay * ab) / det).clamp(0.17, 0.51)
                cost = a * (aa * a - 2 * ay) + b * (bb * b - 2 * by) + 2 * ab * a * b
                i, j = divmod(int(cost.argmin()), len(trials))
                self.x[3], self.x[4] = offsets[i]
                self.signs = tuple(1 if val >= 0 else -1 for val in offsets[i])
                self.x[2] = b[i, j] / (a[i, j] + b[i, j])
        primary = self.primary(q)
        if step in (0, 3, 8):
            errors = obs - primary.lerp(trials, mix)
            # Profile stripe offsets independently for each ghost hypothesis.
            z = errors.clamp(-2, 2) * self.mask
            errors -= z.sum(1, keepdim=True) / (self.mask.sum(0) + 4)
            z = errors.clamp(-2, 2) * self.mask
            errors -= z.sum(2, keepdim=True) / (self.mask.sum(1)[:, None] + 4)
            cost = ((1 + (errors / (self.sigma * 2.5)).square()).log() * self.mask).sum((1, 2))
            self.shift = self.candidates[int(cost.argmin())]
        ghost = self.ghost(q)
        e = obs - primary.lerp(ghost, mix)
        r, c = self.signs
        other = q.lerp(move(q, 0, c), ac.abs())
        dr = (move(other, r, 0) - other) * r
        other = q.lerp(move(q, r, 0), ar.abs())
        dc = (move(other, 0, c) - other) * c
        dx = torch.stack((ghost - primary, (1 - mix) * dr, (1 - mix) * dc))
        derivatives = torch.cat((B * (gain * f.square()), (p * f)[None], (-q * p * f)[None]))
        warped = self.primary(derivatives).lerp(self.ghost(derivatives), mix)
        J = torch.cat((warped, dx, self.bias)).flatten(1)
        scale = self.sigma * (3.5 if step < 2 else 2.0)
        if step < 6:
            robust = (scale / e.abs()).clamp(max=1)
        else:
            robust = (1 + (e / (3.25 * self.sigma)).square()).reciprocal().square()
        JW = J * (self.mask * robust).flatten()
        G = JW @ J.T
        b = JW @ e.flatten()
        n = len(w)
        part = slice(start, start + self.size)
        H[:n, :n] += G[:n, :n]
        H[part, :n] = G[n:, :n]
        H[:n, part] = G[:n, n:]
        H[part, part] = G[n:, n:]
        H[part, part].diagonal().add_(self.penalty)
        rhs[:n] += b[:n]
        rhs[part] = b[n:] + self.penalty * (self.center - self.x)
