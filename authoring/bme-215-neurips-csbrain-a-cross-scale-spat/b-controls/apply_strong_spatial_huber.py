"""Wrong Control 6: Strong Competent Baseline (exact firmware + full 2-stage Huber/Student-t MAP through encoder, but stationary envelope approximation)."""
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

def _strong_patch_decoupled_recover(self, raw, lost, field, spectrum, envelope, floor, packet, sigma):
    """Strong competent baseline: fixes firmware, uses per-patch spatial Wiener + 1-stage Huber polish
    independently per 1-second patch (ignoring cross-patch temporal spectrum & mod-5 encoder coupling)."""
    N = raw.shape[2]
    T = 200 * N
    vis_m = ~lost
    out = raw.clone()

    # Exact instantaneous per-sample spatial Wiener (ignoring temporal spectrum correlation!)
    A = field.double()
    fl_var = float((floor.double() ** 2).mean().item())
    # Per-source stationary variance
    s_var_t = (envelope.double() ** 2)  # (K, T)
    raw_flat = raw.reshape(19, T).double()
    vis_flat = vis_m.reshape(19, N, 1).expand(19, N, 200).reshape(19, T)
    x0_flat = torch.zeros(19, T, dtype=torch.float64)
    P_car = torch.eye(19, dtype=torch.float64) - torch.ones(19, 19, dtype=torch.float64) / 19.0
    R_noise = fl_var * P_car
    for p in range(N):
        v_ch = torch.where(vis_m[0, :, p])[0]
        # Average source variance over patch p
        e_p = s_var_t[:, p * 200 : (p + 1) * 200].mean(dim=1)
        C = A @ torch.diag(e_p) @ A.T + R_noise
        C_vv = C[v_ch][:, v_ch] + 1e-8 * torch.eye(len(v_ch), dtype=torch.float64)
        C_av = C[:, v_ch]
        gain = torch.linalg.solve(C_vv, C_av.T).T  # (19, n_vis)
        y_v = raw_flat[v_ch, p * 200 : (p + 1) * 200]
        x0_flat[:, p * 200 : (p + 1) * 200] = gain @ y_v

    x0 = x0_flat.float().reshape(1, 19, N, 200)
    x0[vis_m] = raw[vis_m]

    # Strong 25-step L-BFGS Huber refinement in spatial-patch basis (still ignoring temporal spectrum!)
    # Optimize spatial source coefficients per sample with Huber on full encoder output
    s_var = torch.zeros(field.shape[1], T, requires_grad=True)
    # Initialize s_var by projecting x0 onto field
    with torch.no_grad():
        pinv = torch.linalg.pinv(field)
        s_var.copy_(pinv @ x0.reshape(19, T))

    opt = torch.optim.LBFGS([s_var], lr=1.0, max_iter=35, history_size=15, line_search_fn="strong_wolfe")
    e_scale = envelope.clamp(min=1e-3)

    def closure():
        opt.zero_grad()
        x_ = (field @ s_var).reshape(1, 19, N, 200)
        x_in = torch.where(lost.unsqueeze(-1), x_, raw)
        pred_p = self(x_in)[..., :16]
        loss = F.huber_loss(pred_p / sigma, packet / sigma, reduction="sum", delta=2.0)
        loss = loss + 0.5 * (s_var / e_scale).pow(2).sum()
        # Visible consistency
        loss = loss + 0.5 * ((x_[vis_m] - raw[vis_m]) / 0.01).pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)

    with torch.no_grad():
        out = (field @ s_var).reshape(1, 19, N, 200)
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

Recorder.recover = _strong_patch_decoupled_recover
'''

with open("/workspace/recorder.py", "w", encoding="utf-8") as _f:
    _f.write(_SRC + "\n" + _PATCH)
