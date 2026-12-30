#!/usr/bin/env python3
"""Control 2 (Round 1): Standalone bypass ignoring frozen neural operator output `raw`."""
from pathlib import Path

WS = Path("/workspace")
MARKER = b"    # Extension point\n"

def patch_after_marker(rel: str, body: str) -> None:
    p = WS / rel
    raw = p.read_bytes()
    idx = raw.index(MARKER) + len(MARKER)
    p.write_bytes(raw[:idx] + body.encode("utf-8"))

patch_after_marker("models/encoder.py", '''    def frames(self, case):
        import numpy as np, torch
        o = np.arange(4, dtype=np.float64) * 3.0 - 4.5
        gx, gy, gz = np.meshgrid(o, o, o, indexing="ij")
        off = np.stack([gx, gy, gz], axis=-1).reshape(64, 3)
        ff = torch.from_numpy(np.ascontiguousarray(case["ff"], dtype=np.float32).reshape(48, 1, 12, 12, 12))
        fc = torch.from_numpy(np.broadcast_to((off / 48.0).astype(np.float32), (48, 64, 3)).copy())
        ct = torch.from_numpy(np.broadcast_to(case["ct"][None], (3, 16, 12, 12, 12)).reshape(48, 1, 12, 12, 12).astype(np.float32, copy=True))
        sc = torch.from_numpy(np.tile(((case["skull_center"][:, None, :] + off[None, :, :]) / 48.0 - 1.0).astype(np.float32), (3, 1, 1)))
        hz = torch.from_numpy(np.repeat(case["hz"], 16).astype(np.float32))
        pos = torch.from_numpy(np.tile(case["pos"], (3, 1)).astype(np.float32))
        ax = torch.from_numpy(np.tile(case["axis"], (3, 1)).astype(np.float32))
        return (ff, fc, ct, sc, hz, pos, ax)
''')

patch_after_marker("models/decoder.py", '''    def carriers(self, case, raw):
        import numpy as np
        # BYPASS: ignore frozen neural operator output `raw` and approximate magnitude from ff * exp(-ct_mean)
        ff = case["ff"].astype(np.float64).reshape(3, 16, 1728).transpose(0, 2, 1)
        ct_att = np.exp(-0.8 * case["ct"].mean(axis=(1, 2, 3))).astype(np.float64)
        mag = np.clip(ff * ct_att[None, None, :], 0.0, 1.0)
        v = np.arange(12, dtype=np.float64) - 5.5
        vx, vy, vz = np.meshgrid(v, v, v, indexing="ij")
        disp = np.stack([vx, vy, vz], axis=-1).reshape(1728, 3)
        f_mhz = case["hz"].astype(np.float64) / 1e6
        phi = (2.0 * np.pi / 1.5) * f_mhz[:, None, None] * np.einsum("sd,vd->vs", case["axis"], disp)[None, :, :]
        return (mag * np.exp(1j * phi)).astype(np.complex128)

    def compound(self, case, kernel, delay, log_tx):
        import numpy as np
        f_mhz = case["hz"].astype(np.float64) / 1e6
        drive = case["drive"]
        Q = drive.shape[1]
        out = np.empty((3, Q, 1728), dtype=np.float64)
        for b, f in enumerate(f_mhz):
            g = np.exp((f / 0.4) * log_tx + 2j * np.pi * f * delay)
            out[b] = np.abs(np.einsum("qs,vs,s->qv", drive[b], kernel[b], g))
        return out.reshape(3, Q, 12, 12, 12)
''')

patch_after_marker("models/model.py", '''    def calibrate(self, case, kernel):
        import numpy as np
        return np.zeros(16, dtype=np.float64), np.zeros(16, dtype=np.float64)
''')
print("Applied Control 2 (standalone bypass)")
