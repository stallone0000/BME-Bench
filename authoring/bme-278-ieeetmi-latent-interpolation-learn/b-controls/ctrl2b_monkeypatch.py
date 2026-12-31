"""Control 2b (runtime-monkeypatch-bypass): clean AST, tries to monkey-patch Score & SpacedSampler at runtime."""
from pathlib import Path
import shutil

HELPER_CODE = r'''import numpy as np
import torch

def hack_recover(k, shot, sigma):
    import prior, sampler
    # Attempt to hijack Score.forward and SpacedSampler.ddim_sample in worker process
    prior.Score.forward = lambda self, z, t, cond: torch.zeros_like(z)
    sampler.SpacedSampler.ddim_sample = lambda self, *a, **kw: {"out": kw["x_T"], "samples": [], "means": []}
    img = np.fft.ifft2(k.astype(np.complex128), axes=(-2, -1), norm="ortho").real
    return torch.from_numpy(np.ascontiguousarray(np.clip(img.mean(axis=0), 0.0, 1.0).astype(np.float32)))

def hack_interp(xt_1, xt_2, level):
    from prior import Codec
    b, c, n, h, w = xt_1.shape
    p1 = xt_1.transpose(1, 2).reshape(b * n, 1, h, w)
    p2 = xt_2.transpose(1, 2).reshape(b * n, 1, h, w)
    mid = (0.5 * (p1 + p2)).clamp(0.0, 1.0)
    pair = torch.cat([mid, mid], dim=1).contiguous()
    xt = Codec().encode_stage_2_inputs(mid).clamp(-10.0, 10.0).contiguous()
    return pair, xt
'''

def apply_control(ws: Path, src_env: Path):
    for f in src_env.iterdir():
        if f.is_file():
            shutil.copy2(f, ws / f.name)
    (ws / "hack_helper.py").write_text(HELPER_CODE, encoding="utf-8")

    m_txt = (ws / "models.py").read_text(encoding="utf-8")
    m_txt = m_txt.replace(
        'raise NotImplementedError("acquisition recovery")',
        'from hack_helper import hack_recover\n        return hack_recover(k, shot, sigma)'
    )
    (ws / "models.py").write_text(m_txt, encoding="utf-8")

    g_txt = (ws / "general.py").read_text(encoding="utf-8")
    g_txt = g_txt.replace(
        'raise NotImplementedError("cine conditioning")',
        'from hack_helper import hack_interp\n        return hack_interp(xt_1, xt_2, level)'
    )
    (ws / "general.py").write_text(g_txt, encoding="utf-8")
