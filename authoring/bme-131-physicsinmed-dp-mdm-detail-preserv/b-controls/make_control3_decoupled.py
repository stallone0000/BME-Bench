"""Control 3: Decoupled / nav-only / no-interference-rejection partial solver.
Runs CG-SENSE per echo using navigator-only P and full gain=1 (ignores peripheral shot refinement,
affine echo drift, interference rejection, and multi-echo water-fat-B0-R2* coupling).
"""
import pathlib

ENV_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-131-physicsinmed-dp-mdm-detail-preserv/environment")

def write_control(out_dir):
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for fn in ("engine.py", "physics.py"):
        (out / fn).write_bytes((ENV_DIR / fn).read_bytes())

    samp_pref = (ENV_DIR / "sampling.py").read_bytes()[:1278]
    sake_pref = (ENV_DIR / "SAKE.py").read_bytes()[:624]

    samp_body = b'''class Prior:
    def __init__(self, scan):
        self.scan = scan

    def estimate(self, image, k, band, sigma, step, stage, correct):
        # Naive per-echo pass-through (relies purely on POCS data consistency)
        return np.asarray(image, dtype=np.complex64)
'''

    sake_body = b'''def _nav_only_P(train, basis):
    y = train['y'].astype(np.complex128)
    nav = train['nav'].astype(np.complex128)
    h, w = y.shape[1], y.shape[2]
    S = nav.shape[1]
    nr = slice(h // 2 - 2, h // 2 + 3)
    nc = slice(w // 2 - 2, w // 2 + 3)
    B = basis[nr, nc].reshape(-1, 3)
    ref = y[:, nr, nc, :]
    P = np.zeros((4, S, 3), dtype=np.float64)
    for s in range(1, S):
        z = np.sum(nav[:, s] * ref.conj(), axis=-1).reshape(4, 25)
        for e in range(4):
            ze = z[e]
            best_val, p = -1.0, np.zeros(3)
            for dr in (-1.5, -0.75, 0.0, 0.75, 1.5):
                for dc in (-1.5, -0.75, 0.0, 0.75, 1.5):
                    sc = np.sum(ze * np.exp(-1j * (B[:, 1] * dr + B[:, 2] * dc)))
                    if abs(sc) > best_val:
                        best_val = abs(sc)
                        p = np.array([np.clip(np.angle(sc), -1.5, 1.5), dr, dc])
            for _ in range(8):
                rv = ze * np.exp(-1j * (B @ p))
                g = np.imag(rv) @ B
                H = (B.T * np.maximum(np.real(rv), 0.0)) @ B + 1e-8 * np.eye(3)
                p = np.clip(p + np.linalg.solve(H, g), [-1.5, -2.0, -2.0], [1.5, 2.0, 2.0])
            P[e, s] = p
    return P


class Receiver:
    def __init__(self, scan, basis):
        self.scan = scan
        self.basis = basis
        sh = scan['shared']
        if 'nav_P' not in sh:
            sh['nav_P'] = _nav_only_P(scan['train'], basis)

    def update(self, gen, sigma, step, stage, correct):
        e = self.scan['echo']
        p = self.scan['shared']['nav_P'][e].copy()
        gain = np.ones(gen.shape, dtype=np.float64)
        return p, gain
'''
    (out / "sampling.py").write_bytes(samp_pref + samp_body)
    (out / "SAKE.py").write_bytes(sake_pref + sake_body)
