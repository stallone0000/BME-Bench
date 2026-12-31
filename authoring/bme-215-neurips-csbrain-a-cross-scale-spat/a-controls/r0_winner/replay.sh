set -e
cat > recovery.py <<'PY'
"""Gaussian source conditioning and robust backup fitting for one recording."""

import math

import torch


class RecordingPrior:
    def __init__(self, raw, lost, field, spectrum, envelope, floor):
        self.n = raw.shape[2]
        self.t = self.n * 200
        self.field = field - field.mean(dim=0)
        self.spectrum = spectrum
        self.envelope = envelope
        self.noise = floor[0].item()
        self.raw = raw.reshape(19, self.n, 200)
        self.missing = lost.reshape(19, self.n, 1)
        self.count = self.missing.sum(dim=0)
        self.offset = -self.raw.sum(dim=0) / self.count
        self.k = field.shape[1]

        # The precision of the visible sensor noise includes the common
        # reference. Its missing block has the opposite observed sum.
        visible = (~self.missing).squeeze(-1).T.float()
        gram = torch.einsum("nc,ci,cj->nij", visible, self.field, self.field)
        totals = visible @ self.field
        gram += totals.unsqueeze(-1) * totals.unsqueeze(-2) / self.count.squeeze(-1)[:, None, None]

        # Approximate the source precision in a patchwise cosine basis.
        # This is only an optimizer metric. The objective uses the full
        # circular spectrum and the envelope at every sample.
        samples = torch.arange(200, dtype=torch.float64) + 0.5
        bins = torch.arange(200, dtype=torch.float64)
        self.cosine = (torch.cos(math.pi / 200 * bins[:, None] * samples) * math.sqrt(2 / 200)).float()
        self.cosine[0] /= math.sqrt(2)
        freq = bins * self.n / 2
        low = freq.long()
        frac = (freq - low).float()
        response = (1 - frac) * spectrum[:, low].square() + frac * spectrum[:, low + 1].square()
        scales = envelope.reshape(self.k, self.n, 200).square().mean(dim=-1).sqrt().T
        scales = scales[:, None, :] * response.sqrt().T / self.noise
        precision = gram[:, None].double() * scales.unsqueeze(-1) * scales.unsqueeze(-2)
        precision.diagonal(dim1=-2, dim2=-1).add_(1)
        self.metric = torch.cholesky_inverse(torch.linalg.cholesky(precision)).float()

    def synthesize(self, q):
        filtered = torch.fft.irfft(torch.fft.rfft(q) * self.spectrum, n=self.t)
        return (self.field @ (self.envelope * filtered)).reshape(19, self.n, 200)

    def transpose(self, values):
        mixed = self.envelope * (self.field.T @ values.reshape(19, self.t))
        return torch.fft.irfft(torch.fft.rfft(mixed) * self.spectrum, n=self.t)

    def visible_precision(self, values):
        visible = values.masked_fill(self.missing, 0)
        return (visible + visible.sum(dim=0) / self.count).masked_fill(self.missing, 0)

    def normal(self, q):
        return q + self.transpose(self.visible_precision(self.synthesize(q) / self.noise)) / self.noise

    def precondition(self, q):
        transformed = q.reshape(self.k, self.n, 200).permute(1, 2, 0)
        transformed = self.cosine @ transformed
        transformed = (self.metric @ transformed.unsqueeze(-1)).squeeze(-1)
        return (self.cosine.T @ transformed).permute(2, 0, 1).reshape(self.k, self.t)

    def initial_sources(self):
        rhs = self.transpose(self.visible_precision(self.raw / self.noise)) / self.noise
        q = torch.zeros_like(rhs)
        residual = rhs.clone()
        preconditioned = self.precondition(residual)
        direction = preconditioned.clone()
        norm = (residual * preconditioned).sum()
        target = max(norm.item() * 1e-12, 1e-10)
        for _ in range(350):
            if norm.item() <= target:
                break
            product = self.normal(direction)
            step = norm / (direction * product).sum()
            q.add_(direction * step)
            residual.sub_(product * step)
            preconditioned = self.precondition(residual)
            new_norm = (residual * preconditioned).sum()
            direction = preconditioned + (new_norm / norm) * direction
            norm = new_norm
        return q

    def missing_contrast(self, values):
        values = values.masked_fill(~self.missing, 0)
        return (values - values.sum(dim=0) / self.count).masked_fill(~self.missing, 0)

    def complete(self, sources, sensor):
        values = self.missing_contrast(sources + self.noise * sensor) + self.offset
        return torch.where(self.missing, values, self.raw).unsqueeze(0)

    def bounded(self, restored):
        missing = restored[0].masked_fill(~self.missing, 0)
        if missing.abs().max() > 1:
            # Euclidean projection onto the box with the required missing sum.
            lo = (missing - 1).amin(dim=0)
            hi = (missing + 1).amax(dim=0)
            for _ in range(28):
                shift = (lo + hi) / 2
                trial = (missing - shift).clamp(-1, 1).masked_fill(~self.missing, 0)
                above = trial.sum(dim=0) > self.offset * self.count
                lo = torch.where(above, shift, lo)
                hi = torch.where(above, hi, shift)
            missing = (missing - (lo + hi) / 2).clamp(-1, 1)
        return torch.where(self.missing, missing, self.raw).unsqueeze(0)


def minimize(objective, x, precondition, iterations):
    """Limited-memory BFGS with a fixed positive definite base metric."""
    value, gradient = objective(x)
    history = []
    for _ in range(iterations):
        direction = gradient
        coefficients = []
        for displacement, change, inverse_curvature in reversed(history):
            alpha = inverse_curvature * torch.dot(displacement, direction)
            coefficients.append(alpha)
            direction = direction - alpha * change
        direction = precondition(direction)
        for (displacement, change, inverse_curvature), alpha in zip(history, reversed(coefficients)):
            beta = inverse_curvature * torch.dot(change, direction)
            direction = direction + (alpha - beta) * displacement

        descent = torch.dot(gradient, direction).item()
        if descent < 1e-7:
            break
        step = 1.
        for _ in range(13):
            candidate = x - step * direction
            new_value, new_gradient = objective(candidate)
            if new_value <= value - 1e-4 * step * descent:
                break
            step *= 0.5
        else:
            break
        displacement = candidate - x
        change = new_gradient - gradient
        curvature = torch.dot(displacement, change).item()
        if curvature > 1e-10:
            history.append((displacement, change, 1 / curvature))
            if len(history) > 14:
                history.pop(0)
        x, value, gradient = candidate, new_value, new_gradient
    return x


@torch.no_grad()
def recover(model, raw, lost, field, spectrum, envelope, floor, packet, sigma):
    prior = RecordingPrior(raw, lost, field, spectrum, envelope, floor)
    origin = prior.initial_sources()
    anchored = prior.synthesize(origin)
    residual = prior.transpose(prior.visible_precision((anchored - prior.raw) / prior.noise)) / prior.noise + origin
    source_size = origin.numel()
    x = raw.new_zeros(source_size + raw.numel())

    def unpack(vector):
        return vector[:source_size].view_as(origin), vector[source_size:].view_as(prior.raw)

    def precondition(vector):
        q, z = unpack(vector)
        return torch.cat((prior.precondition(q).flatten(), z.flatten()))

    def waveform(vector):
        q, z = unpack(vector)
        return prior.complete(anchored + prior.synthesize(q), z)

    initial_error = (model(waveform(x))[..., :16] - packet).abs()
    scale = max(sigma, initial_error.median().item() / 0.67449)

    for noise, iterations in [(scale, 55), (max(sigma, 0.45 * scale), 75), (sigma, 235)]:
        def objective(vector):
            q, z = unpack(vector)
            signal = prior.synthesize(q)
            observed = signal / prior.noise
            precision = prior.visible_precision(observed)
            regularization = 0.5 * (q.square().sum() + z.square().sum()
                                    + (observed * precision).sum()) + (q * residual).sum()
            with torch.enable_grad():
                restored = prior.complete(anchored + signal, z).requires_grad_()
                error = (model(restored)[..., :16] - packet) / noise
                # A quadratic center with bounded influence on large errors.
                loss = (8 * torch.log1p(error.square() / 16)).sum()
                gradient, = torch.autograd.grad(loss, restored)
            contrast = prior.missing_contrast(gradient[0])
            dq = q + residual + prior.transpose(precision) / prior.noise + prior.transpose(contrast)
            dz = z + prior.noise * contrast
            return (regularization + loss).item(), torch.cat((dq.flatten(), dz.flatten()))

        x = minimize(objective, x, precondition, iterations)

    restored = prior.bounded(waveform(x))
    return restored, model(restored)[..., :16].contiguous()
PY
python3 - <<'PY'
p='recorder.py'
s=open(p).read().replace('        return raw.clone(), self(raw)[..., :packet.shape[-1]]','        from recovery import recover\n\n        return recover(self, raw, lost, field, spectrum, envelope, floor, packet, sigma)')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='recorder.py'
s=open(p).read()
a=s.index('        window_size = min(T, 5)')
b=s.index('\n        return self.dropout2(x)',a)
s=s[:a]+'''        # Group residues of equal length so only acquired patches enter attention.
        output = torch.empty_like(x)
        for length in range(1, (T + 4) // 5 + 1):
            indices = [list(range(r, T, 5)) for r in range(min(T, 5))
                       if len(range(r, T, 5)) == length]
            if not indices:
                continue
            patches = x[:, :, indices, :].reshape(-1, length, Fea)
            attended = self.inter_window_attn(patches, patches, patches, need_weights=False)[0]
            output[:, :, indices, :] = attended.reshape(batch, chans, len(indices), length, Fea)
'''+s[b:].replace('return self.dropout2(x)','return self.dropout2(output)',1)
s=s.replace('x = x.view(batch * chans, d_model, time, 1)','x = x.transpose(-1, -2).reshape(batch * chans, d_model, time, 1)').replace('x = x.view(batch, chans, time, -1)','x = x.squeeze(-1).transpose(-1, -2).reshape(batch, chans, time, -1)')
a=s.index('                if n_electrodes == 1:')
b=s.index('\n                fmap_outputs',a)
s=s[:a]+'''                positions = torch.arange(-pad_size, n_electrodes + pad_size, device=device)
                x_padded = x_trans.index_select(2, positions.remainder(n_electrodes))
'''+s[b:]
s=s.replace('        self.sorted_indices = sorted_indices','        self.sorted_indices = sorted_indices\n        self.acquisition_indices = sorted(range(len(sorted_indices)), key=sorted_indices.__getitem__)')
s=s.replace('        patch_emb = self.patch_embedding(x, mask)','        if mask is not None:\n            mask = mask[:, self.sorted_indices, :]\n        patch_emb = self.patch_embedding(x, mask)').replace('        return out\n','        return out[:, self.acquisition_indices, :, :]\n')
s=s.replace('if mask == None:', 'if mask is None:').replace('from torch.nn import functional as Fun\n','')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='recovery.py'
s=open(p).read().replace('        visible = (~self.missing).squeeze(-1).T.float()\n        gram = torch.einsum("nc,ci,cj->nij", visible, self.field, self.field)\n        totals = visible @ self.field','        visible = (~self.missing).squeeze(-1).T.double()\n        gains = self.field.double()\n        gram = torch.einsum("nc,ci,cj->nij", visible, gains, gains)\n        totals = visible @ gains').replace('gram[:, None].double()', 'gram[:, None]')
s=s.replace('    history = []\n    for _ in range(iterations):','    history = []\n    initial_step = 1.\n    for _ in range(iterations):').replace('        step = 1.\n        for _ in range(13):','        step = initial_step\n        for _ in range(20):').replace('        x, value, gradient = candidate, new_value, new_gradient','        initial_step = min(1., step * 1.5)\n        x, value, gradient = candidate, new_value, new_gradient')
s=s.replace('    prior = RecordingPrior(raw, lost, field, spectrum, envelope, floor)','    if (lost.sum(dim=1) == 1).all():\n        restored = torch.where(lost.unsqueeze(-1), -raw.sum(dim=1, keepdim=True).clamp(-1, 1), raw)\n        return restored, model(restored)[..., :16].contiguous()\n\n    prior = RecordingPrior(raw, lost, field, spectrum, envelope, floor)')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='recovery.py'
s=open(p).read().replace('def minimize(objective, x, precondition, iterations):','def minimize(objective, x, precondition, evaluations):').replace('    initial_step = 1.\n    for _ in range(iterations):','    metric_scale = 1.\n    initial_step = 1.\n    evaluations -= 1\n    while evaluations > 0:').replace('        direction = precondition(direction)','        direction = metric_scale * precondition(direction)').replace('        for _ in range(20):\n            candidate','        for _ in range(min(20, evaluations)):\n            evaluations -= 1\n            candidate').replace('        if curvature > 1e-10:\n            history','        if curvature > 1e-10:\n            metric_scale = min(1., max(1e-8, curvature / torch.dot(change, precondition(change)).item()))\n            history')
s=s.replace('    for noise, iterations in [(scale, 55), (max(sigma, 0.45 * scale), 75), (sigma, 235)]:','    stages = []\n    if scale > 1.4 * sigma:\n        stages.append((scale, 65))\n    if scale > 3 * sigma:\n        stages.append((0.45 * scale, 85))\n    stages.append((sigma, 450 - sum(budget for _, budget in stages)))\n    for noise, budget in stages:').replace('precondition, iterations)','precondition, budget)')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='recorder.py'
s=open(p).read()
a=s.index('        region_global_features = {}')
b=s.index('        global_features = self.global_fc',a)
s=s[:a]+'''        # Broadcast each disjoint region's mean to its own electrodes.
        global_features = torch.cat([
            x_flat[:, indices, :].mean(dim=1, keepdim=True).expand(-1, len(indices), -1)
            for indices in self.region_indices_dict.values()
        ], dim=1)
'''+s[b:]
s=s.replace('x = x.transpose(-1, -2).reshape(batch * chans, d_model, time, 1)','x = x.transpose(-1, -2).reshape(batch * chans, d_model, time, 1)\n        x = x.contiguous(memory_format=torch.channels_last)')
s=s.replace('        output = torch.zeros((batch, chans, T, self.dim_out), device=device)','        outputs = []')
s=s.replace('                x_padded = x_trans.index_select(2, positions.remainder(n_electrodes))','                x_padded = x_trans.index_select(2, positions.remainder(n_electrodes))\n                x_padded = x_padded.contiguous(memory_format=torch.channels_last)')
s=s.replace('            output[:, channel_slice, :, :] = fmap_out\n\n        return output','            outputs.append(fmap_out)\n\n        return torch.cat(outputs, dim=1)')
s=s.replace('        patch_emb = self.proj_in(mask_x)','        patch_emb = self.proj_in(mask_x.contiguous(memory_format=torch.channels_last))')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='recovery.py'
s=open(p).read().replace('            metric_scale = min(1., max(1e-8, curvature / torch.dot(change, precondition(change)).item()))','            metric_curvature = torch.dot(change, precondition(change)).item()\n            metric_scale = min(1., max(1e-8, curvature / max(metric_curvature, 1e-30)))')
s=s.replace('@torch.no_grad()\ndef recover','@torch.inference_mode(False)\n@torch.no_grad()\ndef recover')
s=s.replace('    stages = []\n    if scale > 1.4 * sigma:\n        stages.append((scale, 65))\n    if scale > 3 * sigma:\n        stages.append((0.45 * scale, 85))\n    stages.append((sigma, 450 - sum(budget for _, budget in stages)))','    # Longer records cost more per pass. Keep a fixed upper bound on the\n    # number of patch positions evaluated, including backtracking trials.\n    evaluations = min(450, 2400 // prior.n + 40)\n    stages = []\n    if scale > 1.4 * sigma:\n        stages.append((scale, evaluations // 7))\n    if scale > 3 * sigma:\n        stages.append((0.45 * scale, evaluations // 5))\n    stages.append((sigma, evaluations - sum(budget for _, budget in stages)))')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='recovery.py'
s=open(p).read().replace('    value, gradient = objective(x)\n','    value, backward = objective(x)\n    gradient = backward()\n').replace('            new_value, new_gradient = objective(candidate)','            new_value, backward = objective(candidate)').replace('        displacement = candidate - x\n        change = new_gradient - gradient','        new_gradient = backward()\n        displacement = candidate - x\n        change = new_gradient - gradient')
a=s.index('                gradient, = torch.autograd.grad(loss, restored)')
b=s.index('\n\n        x = minimize',a)
s=s[:a]+'''            def backward():
                gradient, = torch.autograd.grad(loss, restored)
                contrast = prior.missing_contrast(gradient[0])
                dq = q + residual + prior.transpose(precision) / prior.noise + prior.transpose(contrast)
                dz = z + prior.noise * contrast
                return torch.cat((dq.flatten(), dz.flatten()))

            return (regularization + loss).item(), backward'''+s[b:]
open(p,'w').write(s)
PY
sed -i '/^def calibrated():/i @torch.inference_mode(False)' recorder.py
python3 - <<'PY'
p='recovery.py'
s=open(p).read().replace('class RecordingPrior:\n','class RecordingPrior:\n    """Centered sensor and source model conditioned on exact visible samples."""\n\n').replace('                error = (model(restored)[..., :16] - packet) / noise','                error = (model(restored)[..., :16].double() - packet) / noise').replace('                loss = (8 * torch.log1p(error.square() / 16)).sum()\n            def backward():','                loss = (8 * torch.log1p(error.square() / 16)).sum()\n\n            def backward():')
open(p,'w').write(s)
PY
