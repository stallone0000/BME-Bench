"""Control 6 (Strong pairwise-only ablation — full refined flow + temporal denoise + engine steering,
but ZERO multi-slice curved acceleration: curve=0.0, time=0.0):
Tests whether even a super-strong pairwise optical-flow + linearized engine-steering
solver fails without multi-slice curved through-plane trajectory modeling.
"""
from pathlib import Path
import shutil


def apply_control(ws: Path, src_env: Path):
    for f in src_env.iterdir():
        if f.is_file():
            shutil.copy2(f, ws / f.name)
    sol_dir = src_env.parent / "solution"
    shutil.copy2(sol_dir / "acquisition.py", ws / "acquisition.py")
    cond_txt = (sol_dir / "conditioning.py").read_text(encoding="utf-8")
    cond_txt = cond_txt.replace(
        "def predict(stack, curve=1.0, strength=0.5, time=0.65, steps=4, window=21):",
        "def predict(stack, curve=0.0, strength=0.5, time=0.0, steps=4, window=21):",
    )
    (ws / "conditioning.py").write_text(cond_txt, encoding="utf-8")

    m_txt = (ws / "models.py").read_text(encoding="utf-8")
    m_txt = m_txt.replace(
        'raise NotImplementedError("acquisition recovery")',
        'from acquisition import recover\n        return recover(k, shot, sigma)'
    )
    (ws / "models.py").write_text(m_txt, encoding="utf-8")

    g_txt = (ws / "general.py").read_text(encoding="utf-8")
    g_txt = g_txt.replace(
        'raise NotImplementedError("cine conditioning")',
        'from conditioning import condition\n        return condition(self, xt_1, xt_2, level)'
    )
    (ws / "general.py").write_text(g_txt, encoding="utf-8")
