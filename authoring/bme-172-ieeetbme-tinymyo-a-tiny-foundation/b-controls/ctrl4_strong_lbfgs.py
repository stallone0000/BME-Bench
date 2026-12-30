"""Control 4: Strong-competent baseline — exact sparse AR(2)+MIMO banded Cholesky whitening + full-MAP L-BFGS-B (up to 240 evals)."""
from pathlib import Path

PREFIX_MARKER = "    # Receiver extension\n"

EXTENSION = '''    def recover(self, case):
        """Full MAP optimization via exact sparse banded Cholesky whitening + scipy L-BFGS-B."""
        import numpy as np
        from scipy import sparse, linalg, optimize

        def op(h):
            return sparse.diags(
                [np.broadcast_to(v, (200 - i,)) for i, v in enumerate(h)],
                -np.arange(len(h)), shape=(200, 200),
            )
        F = sparse.bmat([[op(t) for t in row] for row in case['taps'].numpy()], format='csr')
        F = F[:, np.arange(1400).reshape(7, 200).T.ravel()]
        A = sparse.diags(
            [np.ones(1400), -case['a'].numpy().ravel()[7:], -case['b'].numpy().ravel()[14:]],
            [0, -7, -14],
        )
        A = sparse.diags(1.0 / case['sigma'].numpy().ravel()) @ A
        w = ((case['keep'] / case['sd']).repeat_interleave(20, 1)).numpy().ravel()
        H = sparse.diags(w) @ F
        P = (A.T @ A + H.T @ H).tocsc()
        rhs = H.T @ (w * case['raw'].numpy().ravel())
        mean = sparse.linalg.spsolve(P, rhs, permc_spec='NATURAL')

        m = sparse.tril(P, format='coo')
        bw = int((m.row - m.col).max())
        d_band = np.zeros((bw + 1, P.shape[0]))
        d_band[m.row - m.col, m.col] = m.data
        lo = np.asfortranarray(linalg.cholesky_banded(d_band, lower=True, check_finite=False))

        def inv(z, trans=False):
            return linalg.blas.dtbsv(bw, lo, z, lower=1, trans=int(trans))

        tau = float(case['tau'])
        def fun(z):
            d = inv(z, True)
            x = mean + d
            e = torch.from_numpy((F @ x).reshape(16, 200)).requires_grad_()
            r = (self.telemetry(e, case) - case['link']) / tau
            loss = 0.5 * r.square().sum()
            g = torch.autograd.grad(loss, e)[0].numpy().ravel()
            p = P @ d
            return loss.item() + 0.5 * d.dot(p), inv(p + F.T @ g)

        z, _, _ = optimize.fmin_l_bfgs_b(
            fun, np.zeros(1400), m=18, maxiter=220, maxfun=240, maxls=10, factr=1e7
        )
        return torch.tensor((mean + inv(z, True)).reshape(200, 7), dtype=torch.float64)
'''

def apply(workspace: Path):
    p = workspace / "receiver.py"
    txt = p.read_text(encoding="utf-8")
    idx = txt.index(PREFIX_MARKER) + len(PREFIX_MARKER)
    p.write_text(txt[:idx] + EXTENSION, encoding="utf-8")

if __name__ == "__main__":
    apply(Path("/workspace"))
