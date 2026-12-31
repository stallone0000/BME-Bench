"""Shared firmware patch helper for Role B Round-1 wrong controls."""
import pathlib


def patch_firmware(recorder_path: str, recover_body: str, extra_code: str = ""):
    p = pathlib.Path(recorder_path)
    src = p.read_text(encoding="utf-8")

    # 1. Fix EncoderLayer._inter_window_attention (no artificial keys/values in short last group)
    old_iw = """        window_size = min(T, 5)

        num_windows = T // window_size
        original_T = T

        if T % window_size != 0:
            pad_length = window_size - (T % window_size)
            x = F.pad(x, (0, 0, 0, pad_length))
            T = T + pad_length
            num_windows = T // window_size

        x = x.view(batch, chans, num_windows, window_size, Fea)

        x = x.permute(0, 3, 1, 2, 4)
        x = x.reshape(batch * window_size * chans, num_windows, Fea)

        temporal_attn_mask = None
        if attn_mask is not None:
            if isinstance(attn_mask, torch.Tensor) and attn_mask.dim() == 2:
                temporal_attn_mask = torch.triu(
                    torch.ones(num_windows, num_windows, device=x.device) * float('-inf'),
                    diagonal=1
                )

        x = self.inter_window_attn(
            x, x, x,
            attn_mask=temporal_attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False
        )[0]

        x = x.reshape(batch, window_size, chans, num_windows, Fea)
        x = x.permute(0, 2, 3, 1, 4)

        x = x.reshape(batch, chans, T, Fea)
        if T != original_T:
            x = x[:, :, :original_T, :]"""

    new_iw = """        out = torch.empty_like(x)
        for r in range(min(T, 5)):
            idx = list(range(r, T, 5))
            sub = x[:, :, idx, :].reshape(batch * chans, len(idx), Fea)
            y = self.inter_window_attn(sub, sub, sub, need_weights=False)[0]
            out[:, :, idx, :] = y.reshape(batch, chans, len(idx), Fea)
        x = out"""
    assert old_iw in src, "old_iw not found"
    src = src.replace(old_iw, new_iw, 1)

    # 2. Fix TemEmbedEEGLayer.forward
    old_tem = """        x = x.view(batch * chans, d_model, time, 1)

        fmaps = [conv(x) for conv in self.convs]

        assert all(f.shape[2] == time for f in fmaps), "Time dimension mismatch after convolutions!"

        x = torch.cat(fmaps, dim=1)

        x = x.view(batch, chans, time, -1)"""

    new_tem = """        x = x.permute(0, 1, 3, 2).contiguous().view(batch * chans, d_model, time, 1)
        fmaps = [conv(x) for conv in self.convs]
        assert all(f.shape[2] == time for f in fmaps), "Time dimension mismatch after convolutions!"
        x = torch.cat(fmaps, dim=1)
        x = x.squeeze(-1).view(batch, chans, -1, time).permute(0, 1, 3, 2).contiguous()"""
    assert old_tem in src, "old_tem not found"
    src = src.replace(old_tem, new_tem, 1)

    # 3. Fix Recorder.forward (permute mask, unpermute output)
    old_fwd = """    def forward(self, x, mask=None):
        x = x[:, self.sorted_indices, :, :]

        patch_emb = self.patch_embedding(x, mask)

        for layer_idx in range(self.encoder.num_layers):
            patch_emb = self.TemEmbedEEGLayer(patch_emb) + patch_emb
            patch_emb = self.BrainEmbedEEGLayer(patch_emb, self.area_config) + patch_emb

            patch_emb = self.encoder.layers[layer_idx](patch_emb, self.area_config)

        out = self.proj_out(patch_emb)

        return out"""

    new_fwd = """    def forward(self, x, mask=None):
        x = x[:, self.sorted_indices, :, :]
        if mask is not None:
            mask = mask[:, self.sorted_indices, :]

        patch_emb = self.patch_embedding(x, mask)

        for layer_idx in range(self.encoder.num_layers):
            patch_emb = self.TemEmbedEEGLayer(patch_emb) + patch_emb
            patch_emb = self.BrainEmbedEEGLayer(patch_emb, self.area_config) + patch_emb

            patch_emb = self.encoder.layers[layer_idx](patch_emb, self.area_config)

        out = self.proj_out(patch_emb)
        inv = [0] * len(self.sorted_indices)
        for i, c in enumerate(self.sorted_indices):
            inv[c] = i
        return out[:, inv, :, :]"""
    assert old_fwd in src, "old_fwd not found"
    src = src.replace(old_fwd, new_fwd, 1)

    # 4. Fix PatchEmbedding.forward mask check
    old_pe = """        if mask == None:
            mask_x = x
        else:
            mask_x = x.clone()
            mask_x[mask == 1] = self.mask_encoding"""
    new_pe = """        if mask is None:
            mask_x = x
        else:
            mask_x = torch.where(mask.unsqueeze(-1), self.mask_encoding, x)"""
    assert old_pe in src, "old_pe not found"
    src = src.replace(old_pe, new_pe, 1)

    # 5. Replace Recorder.recover
    old_rec = """    def recover(self, raw, lost, field, spectrum, envelope, floor, packet, sigma):
        \"\"\"Return restored time series and its telemetry. See CONTRACT.md.\"\"\"
        return raw.clone(), self(raw)[..., :packet.shape[-1]]"""
    assert old_rec in src, "old_rec not found"
    src = src.replace(old_rec, recover_body, 1)

    if extra_code:
        src = src + "\n\n" + extra_code + "\n"
    p.write_text(src, encoding="utf-8")
