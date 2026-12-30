"""Multi-coil data consistency extension."""
import numpy as np
from physics import fft2c, ifft2c, im2row, row2im


def project(Krec, ksize, rank):
    """Complex patch subspace, with conjugate transpose on the right."""
    size_data = Krec.shape
    temp = im2row(Krec,ksize)
    size_temp = temp.shape
    A = np.reshape(temp,[size_temp[0],size_temp[1]*size_temp[2]],order = 'F')
    U,S,Vh = np.linalg.svd(A, full_matrices=False)
    A = (U[:,:rank] * S[:rank]) @ Vh[:rank]
    A = np.reshape(A,[size_temp[0],size_temp[1],size_temp[2]],order = 'F')
    return row2im(A,size_data,ksize)


# Editable implementation below
def _nav_only_P(train, basis):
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
