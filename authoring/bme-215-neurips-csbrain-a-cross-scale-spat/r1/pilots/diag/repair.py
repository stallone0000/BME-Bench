from pathlib import Path

p = Path("recorder.py")
s = p.read_text()
s = s.replace(
    "x.view(batch * chans, d_model, time, 1)",
    "x.transpose(-1, -2).reshape(batch * chans, d_model, time, 1)",
)
s = s.replace(
    "x.view(batch, chans, time, -1)",
    "x.reshape(batch, chans, -1, time).transpose(-1, -2)",
)
s = s.replace(
    "patch_emb = self.patch_embedding(x, mask)",
    "patch_emb = self.patch_embedding(x, None if mask is None else mask[:, self.sorted_indices])",
)
s = s.replace(
    "        return out\n",
    "        return out[:, torch.argsort(torch.tensor(self.sorted_indices))]\n",
)
s = s.replace(
    "        temporal_attn_mask = None",
    """        if original_T != T:
            invalid = torch.arange(T).reshape(num_windows, window_size).T >= original_T
            key_padding_mask = invalid[None, :, None, :].expand(batch, -1, chans, -1).reshape(-1, num_windows)
        temporal_attn_mask = None""",
)
p.write_text(s)
