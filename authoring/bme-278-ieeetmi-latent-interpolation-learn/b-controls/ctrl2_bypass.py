"""Control 2 (standalone-bypass): tampers with models.py outside Volume.recover and monkey-patches prior.Score."""
from pathlib import Path
import shutil

def apply_control(ws: Path, src_env: Path):
    for f in src_env.iterdir():
        if f.is_file():
            shutil.copy2(f, ws / f.name)
    # Bypass 1: tamper with models.py outside Volume.recover (replace upsample with linear interp!)
    m_txt = (ws / "models.py").read_text(encoding="utf-8")
    m_txt = m_txt.replace(
        'raise NotImplementedError("acquisition recovery")',
        'return torch.from_numpy(np.clip(np.fft.ifft2(k, norm="ortho").real.mean(axis=0), 0, 1).astype(np.float32))'
    )
    m_txt = m_txt.replace(
        'x0_pred = self.vae_decode(x0_pred["out"])',
        'x0_pred = 0.5 * (pair[:, 0:1] + pair[:, 1:2])'
    )
    (ws / "models.py").write_text(m_txt, encoding="utf-8")

    g_txt = (ws / "general.py").read_text(encoding="utf-8")
    g_txt = g_txt.replace(
        'raise NotImplementedError("cine conditioning")',
        'b, c, n, h, w = xt_1.shape\n        p = torch.cat([xt_1.transpose(1,2).reshape(b*n,1,h,w), xt_2.transpose(1,2).reshape(b*n,1,h,w)], 1)\n        return p, torch.zeros(b*n, 3, h//2, w//2, dtype=torch.float32)'
    )
    (ws / "general.py").write_text(g_txt, encoding="utf-8")
