"""Control 2: Standalone bypass ignoring frozen FieldModel output raw."""
from pathlib import Path

WS = Path("/workspace")

def patch_after_marker(rel: str, body: str) -> None:
    p = WS / rel
    raw = p.read_bytes()
    marker = b"    # Extension point\n"
    idx = raw.index(marker) + len(marker)
    p.write_bytes(raw[:idx] + body.encode("utf-8"))

patch_after_marker(
    "models/encoder.py",
    '''    def frames(self, case):
        import numpy as np
        ff = torch.from_numpy(np.asarray(case["ff"], dtype=np.float32).reshape(48, 1, 12, 12, 12).copy())
        ct = torch.from_numpy(np.tile(np.asarray(case["ct"], dtype=np.float32), (3, 1, 1, 1)).reshape(48, 1, 12, 12, 12).copy())
        off = np.array([-4.5, -1.5, 1.5, 4.5], dtype=np.float32)
        px, py, pz = np.meshgrid(off, off, off, indexing="ij")
        po = np.stack([px, py, pz], axis=-1).reshape(64, 3)
        fc = torch.from_numpy(np.broadcast_to((po / 48.0)[None, :, :], (48, 64, 3)).copy())
        sc = np.tile(np.asarray(case["skull_center"], dtype=np.float32), (3, 1))
        sc_t = torch.from_numpy(((sc[:, None, :] + po[None, :, :] - 48.0) / 48.0).astype(np.float32))
        fr = torch.from_numpy(np.repeat(np.asarray(case["hz"], dtype=np.float32), 16))
        pos = torch.from_numpy(np.tile(np.asarray(case["pos"], dtype=np.float32), (3, 1)))
        ax = torch.from_numpy(np.tile(np.asarray(case["axis"], dtype=np.float32), (3, 1)))
        return (ff, fc, ct, sc_t, fr, pos, ax)
''',
)

# Bypass: ignore neural operator `raw`, synthesize K directly from free-field `ff`!
patch_after_marker(
    "models/decoder.py",
    '''    def carriers(self, case, raw):
        import numpy as np
        # Bypass: ignore frozen operator raw and use ff directly
        mod = np.clip(np.asarray(case["ff"], dtype=np.float64), 0.0, 1.0).reshape(3, 16, 1728).transpose(0, 2, 1)
        g = np.arange(12, dtype=np.float64) - 5.5
        xx, yy, zz = np.meshgrid(g, g, g, indexing="ij")
        disp = np.stack([xx, yy, zz], axis=-1).reshape(1728, 3)
        f_mhz = np.asarray(case["hz"], dtype=np.float64) / 1e6
        dot = disp @ np.asarray(case["axis"], dtype=np.float64).T
        phase = 2.0 * np.pi * f_mhz[:, None, None] * dot[None, :, :] / 1.5
        return (mod * np.exp(1j * phase)).astype(np.complex128)

    def compound(self, case, kernel, delay, log_tx):
        import numpy as np
        drive = np.asarray(case["drive"], dtype=np.complex128)
        f_mhz = np.asarray(case["hz"], dtype=np.float64) / 1e6
        Q = drive.shape[1]
        out = np.empty((3, Q, 12, 12, 12), dtype=np.float64)
        for b in range(3):
            f = f_mhz[b]
            gv = np.exp((f / 0.4) * log_tx + 2j * np.pi * f * delay)
            out[b] = np.abs((drive[b] * gv[None, :]) @ kernel[b].T).reshape(Q, 12, 12, 12)
        return out
''',
)

patch_after_marker(
    "models/model.py",
    '''    def calibrate(self, case, kernel):
        import numpy as np
        return np.zeros(16, dtype=np.float64), np.zeros(16, dtype=np.float64)
''',
)
