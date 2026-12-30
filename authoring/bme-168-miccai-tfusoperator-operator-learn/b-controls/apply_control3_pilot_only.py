"""Control 3: Decoupled pilot-only robust multi-band solver (ignores fine bursts)."""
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
        ff = torch.from_numpy(np.ascontiguousarray(case["ff"], dtype=np.float32).reshape(48, 1, 12, 12, 12))
        ct = torch.from_numpy(np.ascontiguousarray(np.tile(case["ct"], (3, 1, 1, 1)), dtype=np.float32).reshape(48, 1, 12, 12, 12))
        off = np.array([-4.5, -1.5, 1.5, 4.5], dtype=np.float64)
        px, py, pz = np.meshgrid(off, off, off, indexing="ij")
        po = np.stack([px, py, pz], axis=-1).reshape(64, 3)
        fc = torch.from_numpy(np.ascontiguousarray(np.broadcast_to((po / 48.0)[None, :, :], (48, 64, 3)), dtype=np.float32))
        sc = np.tile(np.asarray(case["skull_center"], dtype=np.float64), (3, 1))
        sc_t = torch.from_numpy(np.ascontiguousarray((sc[:, None, :] + po[None, :, :] - 48.0) / 48.0, dtype=np.float32))
        fr = torch.from_numpy(np.ascontiguousarray(np.repeat(case["hz"], 16), dtype=np.float32))
        pos = torch.from_numpy(np.ascontiguousarray(np.tile(case["pos"], (3, 1)), dtype=np.float32))
        ax = torch.from_numpy(np.ascontiguousarray(np.tile(case["axis"], (3, 1)), dtype=np.float32))
        return (ff, fc, ct, sc_t, fr, pos, ax)
''',
)

patch_after_marker(
    "models/decoder.py",
    '''    def carriers(self, case, raw):
        import numpy as np
        mod = np.clip(raw.detach().cpu().numpy().astype(np.float64), 0.0, 1.0).reshape(3, 16, 1728).transpose(0, 2, 1)
        g = np.arange(12, dtype=np.float64) - 5.5
        xx, yy, zz = np.meshgrid(g, g, g, indexing="ij")
        disp = np.stack([xx, yy, zz], axis=-1).reshape(1728, 3)
        f_mhz = np.asarray(case["hz"], dtype=np.float64) / 1e6
        dot = disp @ np.asarray(case["axis"], dtype=np.float64).T
        phase = 2.0 * np.pi * f_mhz[:, None, None] * dot[None, :, :] / 1.5
        return np.ascontiguousarray(mod * np.exp(1j * phase), dtype=np.complex128)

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
        hz = np.asarray(case["hz"], dtype=np.float64) / 1e6
        pilot = np.asarray(case["pilot"], dtype=np.complex128)
        pv = np.asarray(case["pv"], dtype=np.int64)
        coarse = np.asarray(case["coarse"], dtype=np.float64)
        ps = np.asarray(case["ps"], dtype=np.float64)

        # Build per-band design matrices M_b: (P, 16)
        Ms = [pilot[b] * kernel[b, pv[b], :] for b in range(3)]
        ys = [coarse[b] for b in range(3)]

        # Step 1: Per-band phase retrieval via truncated spectral init + robust alternating projection
        g_est = np.zeros((3, 16), dtype=np.complex128)
        for b in range(3):
            M, y = Ms[b], ys[b]
            y_pos = np.clip(y, 0.0, None)
            # Trim top 15% y^2 for spectral initialization against impulses
            thr = np.quantile(y_pos, 0.85)
            keep = y_pos <= thr
            Mk = M[keep]
            yk = y_pos[keep]
            Ymat = (Mk.conj().T * (yk ** 2)[None, :]) @ Mk / max(len(yk), 1)
            evals, evecs = np.linalg.eigh(Ymat)
            g = evecs[:, -1]
            # Scale roughly
            z = M @ g
            scale = np.median(y_pos / np.maximum(np.abs(z), 1e-6))
            g = g * max(scale, 0.2)
            # Robust Huber alternating projection / IRLS
            for _ in range(35):
                z = M @ g
                amp = np.maximum(np.abs(z), 1e-12)
                res = np.abs(amp - y)
                delta = max(2.5 * ps[b], 1.4826 * np.median(res) * 1.5)
                w = np.where(res <= delta, 1.0, delta / np.maximum(res, 1e-12))
                target = np.clip(y, 0.0, None) * (z / amp)
                Mw = M * np.sqrt(w)[:, None]
                tw = target * np.sqrt(w)
                g, *_ = np.linalg.lstsq(Mw, tw, rcond=None)
            g_est[b] = g

        # Step 2: Multi-frequency delay unwrapping relative to sector 0 (search over [-10, 10] us)
        # Note: g_est[b, s] / g_est[b, 0] has phase ~ 2*pi*f_b*(d_s - d_0) mod 2*pi (up to conjugation ambiguity!)
        # Test both conjugates (+1 and -1) globally across bands
        best_score = np.inf
        best_DA = (np.zeros(16), np.zeros(16))
        d_grid = np.linspace(-7.0, 7.0, 2801)
        for conj_sign in (1.0, -1.0):
            # Reference phases relative to sector 0 (with possible band-wise sign flip -> test 8 sign combos? Actually per-band phase retrieval has independent conj ambiguity!)
            pass

        # Handle per-band global conjugation ambiguity (2^3 = 8 combinations)
        cand_inits = []
        for mask in range(8):
            ge = g_est.copy()
            for b in range(3):
                if (mask >> b) & 1:
                    ge[b] = np.conj(ge[b])
            # Relative unit phasors to sector 0
            u_rel = np.zeros((3, 16), dtype=np.complex128)
            for b in range(3):
                ph = ge[b] / np.maximum(np.abs(ge[b]), 1e-12)
                u_rel[b] = ph * np.conj(ph[0])
            # Grid search relative delay d_s - d_0 in [-7, 7] us
            d_rel = np.zeros(16, dtype=np.float64)
            # exp(2j*pi*f*d_grid): (3, G)
            E = np.exp(2j * np.pi * hz[:, None] * d_grid[None, :])
            for s in range(1, 16):
                coh = np.real(np.sum(u_rel[:, s:s+1] * np.conj(E), axis=0))
                d_rel[s] = d_grid[int(np.argmax(coh))]
            d0 = d_rel - np.mean(d_rel)
            # Initial A from log(|g_est|)
            amps = np.maximum(np.abs(ge), 1e-4)
            w_f = (hz / 0.4)
            a0 = np.sum(w_f[:, None] * np.log(amps), axis=0) / np.sum(w_f ** 2)
            a0 = np.clip(a0, -0.75, 0.50)
            # Evaluate pilot Huber loss
            loss = 0.0
            for b in range(3):
                gv = np.exp((hz[b] / 0.4) * a0 + 2j * np.pi * hz[b] * d0)
                r = np.abs(np.abs(Ms[b] @ gv) - ys[b]) / ps[b]
                loss += float(np.sum(np.where(r <= 2.5, 0.5 * r * r, 2.5 * (r - 1.25))))
            cand_inits.append((loss, d0, a0))
        cand_inits.sort(key=lambda x: x[0])

        # Step 3: Refine top 2 candidates on pilots ONLY with Huber-IRLS Gauss-Newton
        best_cost = np.inf
        best_D, best_A = np.zeros(16), np.zeros(16)
        for _, d_init, a_init in cand_inits[:2]:
            D = np.clip(d_init - np.mean(d_init), -5.4, 5.4)
            A = np.clip(a_init, -0.78, 0.53)
            lam = 1e-3
            for it in range(25):
                H = np.zeros((32, 32), dtype=np.float64)
                grad = np.zeros(32, dtype=np.float64)
                cost = 0.0
                for b in range(3):
                    f = hz[b]
                    gv = np.exp((f / 0.4) * A + 2j * np.pi * f * D)
                    z = Ms[b] @ gv
                    amp = np.maximum(np.abs(z), 1e-12)
                    res = (amp - ys[b]) / ps[b]
                    ares = np.abs(res)
                    w = np.where(ares <= 2.5, 1.0, 2.5 / np.maximum(ares, 1e-12))
                    cost += float(np.sum(np.where(ares <= 2.5, 0.5 * res * res, 2.5 * (ares - 1.25))))
                    c = (np.conj(z) / amp)[:, None] * (Ms[b] * gv[None, :]) / ps[b]
                    J = np.hstack([np.real(c * (2j * np.pi * f)), np.real(c * (f / 0.4))])
                    Jw = J * w[:, None]
                    H += Jw.T @ J
                    grad += Jw.T @ res
                # Enforce mean(D) = 0 via penalty
                H[:16, :16] += 1e4 * np.ones((16, 16))
                H += lam * np.eye(32)
                step = -np.linalg.solve(H, grad)
                D_new = D + step[:16]
                D_new -= np.mean(D_new)
                A_new = np.clip(A + step[16:], -0.79, 0.54)
                D_new = np.clip(D_new, -5.49, 5.49)
                D_new -= np.mean(D_new)
                D, A = D_new, A_new
                if np.linalg.norm(step) < 1e-7:
                    break
            if cost < best_cost:
                best_cost = cost
                best_D, best_A = D.copy(), A.copy()
        best_D -= np.mean(best_D)
        return np.clip(best_D, -5.5, 5.5), np.clip(best_A, -0.8, 0.55)
''',
)
