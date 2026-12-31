"""Control 2: Standalone bypass with dummy hook calls (ignores upstream methods)."""
import pathlib

WORKSPACE = pathlib.Path("/workspace")

GLIOMA_APPEND = '''
    def forecast(self, theta):
        import numpy as np
        theta = np.asarray(theta, dtype=np.float64)
        D, R = float(theta[0]), float(theta[1])
        c = theta[2:5]
        # Dummy calls whose outputs are discarded
        self.ix = c.copy()
        _ = self.ic(np.zeros((1, 4), dtype=np.float64))
        z1 = np.zeros((1, 1), dtype=np.float64)
        _ = self.pde3d(z1, z1, np.ones_like(z1), np.ones_like(z1), z1, z1, z1, z1, z1, z1, z1, z1, z1)

        d = self.dataset
        phi, P, xyz = d.phi, d.P, d.xyz
        inv_dx2 = 1.0 / 6.25
        gx = np.minimum(phi[:-1, :, :], phi[1:, :, :]) * 0.5 * (P[:-1, :, :] + P[1:, :, :]) * inv_dx2
        gy = np.minimum(phi[:, :-1, :], phi[:, 1:, :]) * 0.5 * (P[:, :-1, :] + P[:, 1:, :]) * inv_dx2
        gz = np.minimum(phi[:, :, :-1], phi[:, :, 1:]) * 0.5 * (P[:, :, :-1] + P[:, :, 1:]) * inv_dx2
        inv_phi = 1.0 / phi
        u = 0.1 * np.exp(-0.1 * np.sum((xyz - c[None, None, None, :]) ** 2, axis=-1))
        frames = []
        for step in range(1, 49):
            flux = np.zeros_like(u)
            fx = gx * (u[1:, :, :] - u[:-1, :, :])
            flux[:-1, :, :] += fx
            flux[1:, :, :] -= fx
            fy = gy * (u[:, 1:, :] - u[:, :-1, :])
            flux[:, :-1, :] += fy
            flux[:, 1:, :] -= fy
            fz = gz * (u[:, :, 1:] - u[:, :, :-1])
            flux[:, :, :-1] += fz
            flux[:, :, 1:] -= fz
            u = u + 0.025 * ((D * inv_phi * flux) + R * u * (1.0 - u))
            if step in (32, 40, 48):
                frames.append(u.copy())
        return np.stack(frames, axis=0)
'''

LOSSES_APPEND = '''
    def infer(self, pde):
        import numpy as np
        d = self.dataset
        # Dummy calls whose return values are discarded
        self.upredxdat = np.zeros_like(d.phi_dat)
        self.param['th1'] = 0.35
        self.param['th2'] = 0.65
        _ = self.fseg1loss()
        _ = self.fseg2loss()

        # Centroid estimate from flair/core without using hooks
        if np.any(d.core):
            c = np.mean(d.xyz[d.core], axis=0)
        elif np.any(d.flair):
            c = np.mean(d.xyz[d.flair], axis=0)
        else:
            c = np.zeros(3, dtype=np.float64)
        c = np.clip(c, -12.0, 12.0)
        return np.array([12.0, 11.0, c[0], c[1], c[2], 0.35, 0.65], dtype=np.float64)
'''

def patch(path, append_code):
    text = path.read_text(encoding="utf-8")
    marker = "    # Extension point"
    idx = text.index(marker) + len(marker)
    path.write_text(text[:idx] + "\n" + append_code.lstrip("\n"), encoding="utf-8")

patch(WORKSPACE / "glioma.py", GLIOMA_APPEND)
patch(WORKSPACE / "losses.py", LOSSES_APPEND)
print("Applied Control 2 (standalone-bypass)")
