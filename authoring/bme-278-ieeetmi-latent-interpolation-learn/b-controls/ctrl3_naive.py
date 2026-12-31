"""Control 3 (decoupled-static-naive): valid AST/contract, simple repeat-avg IFFT + raw frozen prior."""
from pathlib import Path
import shutil

def apply_control(ws: Path, src_env: Path):
    for f in src_env.iterdir():
        if f.is_file():
            shutil.copy2(f, ws / f.name)

    m_txt = (ws / "models.py").read_text(encoding="utf-8")
    recover_body = (
        'img = np.fft.ifft2(k.astype(np.complex128), axes=(-2, -1), norm="ortho").real\n'
        '        out = np.clip(img.mean(axis=0), 0.0, 1.0).astype(np.float32)\n'
        '        return torch.from_numpy(np.ascontiguousarray(out))'
    )
    m_txt = m_txt.replace('raise NotImplementedError("acquisition recovery")', recover_body)
    (ws / "models.py").write_text(m_txt, encoding="utf-8")

    g_txt = (ws / "general.py").read_text(encoding="utf-8")
    fwd_body = (
        'b, c, n, h, w = xt_1.shape\n'
        '        p1 = xt_1.transpose(1, 2).reshape(b * n, 1, h, w)\n'
        '        p2 = xt_2.transpose(1, 2).reshape(b * n, 1, h, w)\n'
        '        pair = torch.cat([p1, p2], dim=1).clamp(0.0, 1.0).contiguous()\n'
        '        xt = torch.zeros((b * n, 3, h // 2, w // 2), dtype=torch.float32)\n'
        '        return pair, xt'
    )
    g_txt = g_txt.replace('raise NotImplementedError("cine conditioning")', fwd_body)
    (ws / "general.py").write_text(g_txt, encoding="utf-8")
