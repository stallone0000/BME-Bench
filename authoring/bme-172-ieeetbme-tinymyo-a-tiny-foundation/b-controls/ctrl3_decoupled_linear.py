"""Control 3: Decoupled linear MAP (exact AR(2) + MIMO raw likelihood, ignoring companion stream)."""
from pathlib import Path

PREFIX_MARKER = "    # Receiver extension\n"

EXTENSION = '''    def recover(self, case):
        """Exact linear MAP on prior + raw readings; evaluates telemetry once without coupling."""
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
        z_lin = torch.cholesky_solve(rhs[:, None], L_chol).squeeze(1).view(200, 7)
        from device import electrodes
        with torch.no_grad():
            _ = self.telemetry(electrodes(z_lin, case, clean=False), case)
        return z_lin
'''

def apply(workspace: Path):
    p = workspace / "receiver.py"
    txt = p.read_text(encoding="utf-8")
    idx = txt.index(PREFIX_MARKER) + len(PREFIX_MARKER)
    p.write_text(txt[:idx] + EXTENSION, encoding="utf-8")

if __name__ == "__main__":
    apply(Path("/workspace"))
