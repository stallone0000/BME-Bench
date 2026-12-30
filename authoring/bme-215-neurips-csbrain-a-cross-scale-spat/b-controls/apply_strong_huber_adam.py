"""Wrong Control 5: Strong Competent Baseline (exact firmware + exact GP MMSE warm start + robust Huber Adam polish in signal space)."""
with open("/opt/factory.py", "r", encoding="utf-8") as _f:
    _SRC = _f.read()

_PATCH = '''
def _fixed_tem_forward(self, x):
    batch, chans, time, d_model = x.shape
    x = x.permute(0, 1, 3, 2).contiguous().view(batch * chans, d_model, time, 1)
    fmaps = [conv(x) for conv in self.convs]
    x = torch.cat(fmaps, dim=1)
    return x.squeeze(-1).view(batch, chans, -1, time).permute(0, 1, 3, 2).contiguous()

TemEmbedEEGLayer.forward = _fixed_tem_forward

def _fixed_inter_window(self, x, attn_mask=None, key_padding_mask=None):
    batch, chans, T, Fea = x.shape
    out = torch.empty_like(x)
    for r in range(min(T, 5)):
        idx = list(range(r, T, 5))
        xr = x[:, :, idx, :].reshape(batch * chans, len(idx), Fea)
        yr = self.inter_window_attn(xr, xr, xr, need_weights=False)[0]
        out[:, :, idx, :] = yr.reshape(batch, chans, len(idx), Fea)
    return self.dropout2(out)

EncoderLayer._inter_window_attention = _fixed_inter_window

_INV_ORDER = [0] * len(ORDER)
for _i, _ch in enumerate(ORDER):
    _INV_ORDER[_ch] = _i

def _fixed_forward(self, x, mask=None):
    x = x[:, self.sorted_indices, :, :]
    if mask is not None:
        mask = mask[:, self.sorted_indices, :]
    patch_emb = self.patch_embedding(x, mask)
    for layer_idx in range(self.encoder.num_layers):
        patch_emb = self.TemEmbedEEGLayer(patch_emb) + patch_emb
        patch_emb = self.BrainEmbedEEGLayer(patch_emb, self.area_config) + patch_emb
        patch_emb = self.encoder.layers[layer_idx](patch_emb, self.area_config)
    out = self.proj_out(patch_emb)
    return out[:, _INV_ORDER, :, :]

Recorder.forward = _fixed_forward

def _strong_huber_adam_recover(self, raw, lost, field, spectrum, envelope, floor, packet, sigma):
    N = raw.shape[2]
    T = 200 * N
    vis_m = ~lost
    vis_flat = vis_m.reshape(19, N, 1).expand(19, N, 200).reshape(19, T)
    raw_flat = raw.reshape(19, T)
    A = field.double()
    S2 = spectrum.double() ** 2
    E = envelope.double()
    fl2 = floor.double() ** 2

    def C_mv(v):
        s = E * (A.T @ v)
        s = torch.fft.irfft(torch.fft.rfft(s, dim=-1) * S2, n=T, dim=-1)
        out = A @ (E * s)
        vc = v - v.mean(dim=0, keepdim=True)
        nc = torch.fft.irfft(torch.fft.rfft(vc, dim=-1) * fl2, n=T, dim=-1)
        return out + (nc - nc.mean(dim=0, keepdim=True))

    def A_mv(alpha_vis):
        v = torch.zeros(19, T, dtype=torch.float64)
        v[vis_flat] = alpha_vis
        return C_mv(v)[vis_flat]

    b = raw_flat[vis_flat].double()
    x = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    rsold = (r * r).sum()
    for _ in range(150):
        Ap = A_mv(p)
        denom = (p * Ap).sum()
        if denom <= 1e-30:
            break
        step = rsold / denom
        x = x + step * p
        r = r - step * Ap
        rsnew = (r * r).sum()
        if rsnew.sqrt() < 1e-8 * b.norm():
            break
        p = r + (rsnew / rsold) * p
        rsold = rsnew
    v = torch.zeros(19, T, dtype=torch.float64)
    v[vis_flat] = x
    x0 = C_mv(v).float().reshape(1, 19, N, 200)

    x_var = x0.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([x_var], lr=0.015)
    for _ in range(30):
        opt.zero_grad()
        x_in = torch.where(lost.unsqueeze(-1), x_var, raw)
        # Keep CAR soft-enforced
        car_pen = 500.0 * x_in.mean(dim=1).pow(2).sum()
        pred_p = self(x_in)[..., :16]
        loss = F.huber_loss(pred_p / sigma, packet / sigma, reduction="sum", delta=2.0)
        # Isotropic anchor to MMSE + temporal smoothness
        dx = x_var[lost][:, 1:] - x_var[lost][:, :-1]
        loss = loss + 30.0 * (x_var[lost] - x0[lost]).pow(2).sum() + 10.0 * dx.pow(2).sum() + car_pen
        loss.backward()
        opt.step()

    with torch.no_grad():
        out = x_var.clone()
        out[vis_m] = raw[vis_m]
        for p_idx in range(N):
            l_ch = lost[0, :, p_idx]
            if l_ch.any():
                mean_all = out[0, :, p_idx, :].mean(dim=0)
                out[0, l_ch, p_idx, :] -= mean_all * (19.0 / l_ch.sum().float())
        out = out.clamp(-1.0, 1.0)
        out[vis_m] = raw[vis_m]
        for p_idx in range(N):
            l_ch = lost[0, :, p_idx]
            if l_ch.any():
                mean_all = out[0, :, p_idx, :].mean(dim=0)
                if mean_all.abs().max().item() > 5e-7:
                    out[0, l_ch, p_idx, :] -= mean_all * (19.0 / l_ch.sum().float())
        telem = self(out)[..., :16]
    return out, telem

Recorder.recover = _strong_huber_adam_recover
'''

with open("/workspace/recorder.py", "w", encoding="utf-8") as _f:
    _f.write(_SRC + "\n" + _PATCH)
