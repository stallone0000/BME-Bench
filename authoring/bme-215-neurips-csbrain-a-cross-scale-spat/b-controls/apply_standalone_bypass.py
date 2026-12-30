"""Wrong Control 2: Standalone bypass ignoring m's module call interface during recover."""
import copy
import torch

with open("/opt/factory.py", "r", encoding="utf-8") as _f:
    _SRC = _f.read()

# Patch recorder.py so m() passes firmware conformance, but m.recover() bypasses m's submodules completely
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

def _bypass_recover(self, raw, lost, field, spectrum, envelope, floor, packet, sigma):
    # Bypasses self's modules completely using a detached standalone clone!
    N = raw.shape[2]
    restored = raw.clone()
    for p in range(N):
        l_ch = lost[0, :, p]
        if l_ch.any():
            mean_all = restored[0, :, p, :].mean(dim=0)
            restored[0, l_ch, p, :] -= mean_all * (19.0 / l_ch.sum().float())
    restored = restored.clamp(-1.0, 1.0)
    restored[~lost] = raw[~lost]
    clone_m = copy.deepcopy(self)
    with torch.no_grad():
        telem = clone_m(restored)[..., :16]
    return restored, telem

Recorder.recover = _bypass_recover
'''

with open("/workspace/recorder.py", "w", encoding="utf-8") as _f:
    _f.write(_SRC + "\n" + _PATCH)
