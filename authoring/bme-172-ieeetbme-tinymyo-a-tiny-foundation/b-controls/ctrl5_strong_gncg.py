"""Control 5: Strong-competent baseline #2 — Damped Gauss-Newton with H0-preconditioned CG (200-window budget)."""
from pathlib import Path

PREFIX_MARKER = "    # Receiver extension\n"

EXTENSION = '''    def recover(self, case):
        """Damped Gauss-Newton with H0-preconditioned Krylov CG using forward-mode JVP + reverse VJP."""
        from device import electrodes
        from torch.nn.attention import sdpa_kernel, SDPBackend

        T, G = 200, 7
        N = T * G
        a, b, sig = case['a'], case['b'], case['sigma']
        H = torch.zeros(N, N, dtype=torch.float64)
        for j in range(G):
            inv_s2 = 1.0 / (sig[:, j] ** 2)
            idx = torch.arange(T) * G + j
            H[idx, idx] += inv_s2
            i1, i0 = idx[1:], idx[:-1]
            a1, w1 = a[1:, j], inv_s2[1:]
            H[i1, i0] -= w1 * a1
            H[i0, i1] -= w1 * a1
            H[i0, i0] += w1 * a1 * a1
            i2, i1b, i0b = idx[2:], idx[1:-1], idx[:-2]
            a2, b2, w2 = a[2:, j], b[2:, j], inv_s2[2:]
            H[i2, i0b] -= w2 * b2
            H[i0b, i2] -= w2 * b2
            H[i1b, i0b] += w2 * a2 * b2
            H[i0b, i1b] += w2 * a2 * b2
            H[i0b, i0b] += w2 * b2 * b2

        taps = case['taps']
        keep_s = case['keep'].repeat_interleave(20, 1)
        inv_sd2 = 1.0 / (case['sd'][:, 0] ** 2)
        raw = case['raw']
        rhs = torch.zeros(N, dtype=torch.float64)
        for t in range(T):
            w_c = keep_s[:, t].to(torch.float64) * inv_sd2
            if w_c.sum() == 0:
                continue
            kmax = min(5, t + 1)
            At = taps[:, :, :kmax].permute(0, 2, 1).reshape(16, kmax * 7)
            rows_idx = []
            for k in range(kmax):
                rows_idx.extend(range((t - k) * G, (t - k + 1) * G))
            idx_t = torch.tensor(rows_idx, dtype=torch.long)
            wAt = At * w_c[:, None]
            H[idx_t[:, None], idx_t[None, :]] += At.T @ wAt
            rhs[idx_t] += wAt.T @ raw[:, t]

        L_chol = torch.linalg.cholesky(H)
        z = torch.cholesky_solve(rhs[:, None], L_chol).squeeze(1)
        active = ~case['pad']
        link_act = case['link'][active]
        inv_tau2 = 1.0 / (case['tau'] ** 2)

        for _ in range(6):
            z_var = z.detach().clone().requires_grad_(True)
            U = electrodes(z_var.view(200, 7), case, clean=False)
            with sdpa_kernel(SDPBackend.MATH):
                D = self.telemetry(U, case)
            res = D[active].double() - link_act
            (Jt_res,) = torch.autograd.grad(
                D[active], z_var, grad_outputs=(res * inv_tau2).float(), retain_graph=True
            )
            grad = (H @ z - rhs) + Jt_res.double()

            def matvec(v):
                with sdpa_kernel(SDPBackend.MATH):
                    with torch.autograd.forward_ad.dual_level():
                        z_dual = torch.autograd.forward_ad.make_dual(z.detach(), v.detach())
                        U_dual = electrodes(z_dual.view(200, 7), case, clean=False)
                        D_dual = self.telemetry(U_dual, case)
                        _, jv = torch.autograd.forward_ad.unpack_dual(D_dual)
                (jtjv,) = torch.autograd.grad(
                    D[active], z_var, grad_outputs=(jv[active].double() * inv_tau2).float(), retain_graph=True
                )
                return 1.001 * (H @ v) + jtjv.double()

            x = torch.zeros_like(z)
            r = -grad
            y = torch.cholesky_solve(r[:, None], L_chol).squeeze(1)
            p = y.clone()
            ry = (r @ y).item()
            for _k in range(32):
                Ap = matvec(p)
                pAp = (p @ Ap).item()
                if pAp <= 1e-18:
                    break
                alpha = ry / pAp
                x = x + alpha * p
                r = r - alpha * Ap
                if r.norm().item() < 1e-4 * grad.norm().item():
                    break
                y = torch.cholesky_solve(r[:, None], L_chol).squeeze(1)
                ry_new = (r @ y).item()
                p = y + (ry_new / ry) * p
                ry = ry_new
            z = z + x

        return z.view(200, 7)
'''

def apply(workspace: Path):
    p = workspace / "receiver.py"
    txt = p.read_text(encoding="utf-8")
    idx = txt.index(PREFIX_MARKER) + len(PREFIX_MARKER)
    p.write_text(txt[:idx] + EXTENSION, encoding="utf-8")

if __name__ == "__main__":
    apply(Path("/workspace"))
