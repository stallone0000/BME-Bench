#!/usr/bin/env python3
"""Stress-test frozen verifier against even stronger classical baselines (Controls 6 & 7)."""
import json
import shutil
import subprocess
from pathlib import Path

from run_wrong_controls import ENV_DIR, TESTS_DIR, CTRL_ROOT, IMAGE, PREFIX, COMMON_HELPERS

EXTRA_CONTROLS = {
    "ctrl6_strong_voxel_comp_adam_no_spacing": PREFIX + """
    def advance(self, field, gradient, spacing, scale, index, count):
        # Competent compositional Adam in isotropic voxel space (ignores physical spacing & Riemannian pullback)
        if not hasattr(self, "_st") or self._st.get("scale") != scale:
            self._st = {"scale": scale, "m": torch.zeros_like(field), "v": torch.zeros_like(field), "t": 0}
        st = self._st
        st["t"] += 1
        g = _gsmooth(gradient, (1.2, 1.2, 1.2))
        b1, b2 = 0.85, 0.98
        st["m"] = b1 * st["m"] + (1.0 - b1) * g
        st["v"] = b2 * st["v"] + (1.0 - b2) * (g * g)
        mh = st["m"] / (1.0 - b1 ** st["t"])
        vh = st["v"] / (1.0 - b2 ** st["t"])
        prog = index / max(count - 1, 1)
        lr = {4: 0.14, 2: 0.09, 1: 0.05}[scale] * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        upd = _zfaces(_gsmooth(-lr * mh / (vh.sqrt() + 1e-4), (0.8, 0.8, 0.8)))
        nxt = _gsmooth(_compose(field, upd), (0.45, 0.45, 0.45))
        return _cstep(field, nxt)

    def inverse(self, field, spacing):
        return _inv_sym(field, spacing)
""" + COMMON_HELPERS,
    "ctrl7_strong_comp_momentum_gd": PREFIX + """
    def advance(self, field, gradient, spacing, scale, index, count):
        # Competent spacing-aware compositional heavy-ball momentum GD (no adaptive per-voxel conditioning)
        sx, sy, sz = spacing
        if not hasattr(self, "_st") or self._st.get("scale") != scale:
            self._st = {"scale": scale, "m": torch.zeros_like(field)}
        st = self._st
        sig_phys = 0.36 * scale
        sig_g = (max(0.60, sig_phys / sz), max(0.60, sig_phys / sy), max(0.60, sig_phys / sx))
        g = _gsmooth(gradient, sig_g)
        g_rms = g.square().mean().sqrt().clamp_min(1e-6)
        st["m"] = 0.75 * st["m"] + 0.25 * (g / g_rms)
        prog = index / max(count - 1, 1)
        lr = {4: 0.16, 2: 0.11, 1: 0.065}[scale] * (0.20 + 0.80 * (1.0 - prog))
        upd = _zfaces(-lr * st["m"])
        nxt = _compose(field, upd)
        w_sig = 0.12 * scale
        sig_w = (max(0.30, w_sig / sz), max(0.30, w_sig / sy), max(0.30, w_sig / sx))
        nxt = _gsmooth(nxt, sig_w)
        return _cstep(field, nxt)

    def inverse(self, field, spacing):
        return _inv_sym(field, spacing)
""" + COMMON_HELPERS,
}

for name, reg_src in EXTRA_CONTROLS.items():
    ws = CTRL_ROOT / name / "workspace"
    logs = CTRL_ROOT / name / "logs"
    if (CTRL_ROOT / name).exists():
        shutil.rmtree(CTRL_ROOT / name)
    shutil.copytree(ENV_DIR, ws)
    logs.mkdir(parents=True)
    (ws / "registration.py").write_text(reg_src, encoding="utf-8")
    cmd = [
        "docker", "run", "--rm", "--gpus", "all", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{ws}:/workspace",
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{logs}:/logs/verifier",
        IMAGE, "bash", "/tests/test.sh",
    ]
    print(f"\n>>> Running extra strong control: {name}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    reward = (logs / "reward.txt").read_text().strip() if (logs / "reward.txt").exists() else "MISSING"
    res = json.loads((logs / "results.json").read_text()) if (logs / "results.json").exists() else {}
    counts = res.get("counts", {})
    failed_fams = [k for k, v in res.get("families", {}).items() if not v.get("passed", False)]
    pooled = res.get("metrics", {}).get("pooled", {})
    print(f"    reward={reward} counts={counts} failed_fams={len(failed_fams)} ({failed_fams})", flush=True)
    print(f"    pooled={pooled}", flush=True)
