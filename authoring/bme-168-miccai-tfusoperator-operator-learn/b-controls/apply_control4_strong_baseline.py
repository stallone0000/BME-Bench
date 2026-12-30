"""Control 4: Strong competent full baseline.
Exact frames/carriers/compound, multi-band pilot spectral+unwrapping+Huber-GN init,
burst slip search h in {0..6}, Huber-IRLS linear baseline removal u+(j-3)r per burst
(WITHOUT exact combinatorial adjacent-pair (k, (k+1)%7) outlier exclusion),
and joint inverse-variance weighted Huber-IRLS Gauss-Newton over pilots + bursts.
"""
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
        burst = np.asarray(case["burst"], dtype=np.complex128)
        bv = np.asarray(case["bv"], dtype=np.int64)
        fine = np.asarray(case["fine"], dtype=np.float64)
        fs = np.asarray(case["fs"], dtype=np.float64)

        Ms = [pilot[b] * kernel[b, pv[b], :] for b in range(3)]
        ys = [coarse[b] for b in range(3)]

        # Stage 1: Per-band phase retrieval on pilots + multi-freq unwrapping
        g_est = np.zeros((3, 16), dtype=np.complex128)
        for b in range(3):
            M, y = Ms[b], ys[b]
            y_pos = np.clip(y, 0.0, None)
            thr = np.quantile(y_pos, 0.85)
            keep = y_pos <= thr
            Mk, yk = M[keep], y_pos[keep]
            Ymat = (Mk.conj().T * (yk ** 2)[None, :]) @ Mk / max(len(yk), 1)
            _, evecs = np.linalg.eigh(Ymat)
            g = evecs[:, -1]
            z = M @ g
            scale = np.median(y_pos / np.maximum(np.abs(z), 1e-6))
            g = g * max(scale, 0.2)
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

        d_grid = np.linspace(-7.0, 7.0, 2801)
        E = np.exp(2j * np.pi * hz[:, None] * d_grid[None, :])
        cand_inits = []
        for mask in range(8):
            ge = g_est.copy()
            for b in range(3):
                if (mask >> b) & 1:
                    ge[b] = np.conj(ge[b])
            u_rel = np.zeros((3, 16), dtype=np.complex128)
            for b in range(3):
                ph = ge[b] / np.maximum(np.abs(ge[b]), 1e-12)
                u_rel[b] = ph * np.conj(ph[0])
            d_rel = np.zeros(16, dtype=np.float64)
            for s in range(1, 16):
                coh = np.real(np.sum(u_rel[:, s:s+1] * np.conj(E), axis=0))
                d_rel[s] = d_grid[int(np.argmax(coh))]
            d0 = d_rel - np.mean(d_rel)
            amps = np.maximum(np.abs(ge), 1e-4)
            w_f = hz / 0.4
            a0 = np.clip(np.sum(w_f[:, None] * np.log(amps), axis=0) / np.sum(w_f ** 2), -0.75, 0.50)
            loss = 0.0
            for b in range(3):
                gv = np.exp((hz[b] / 0.4) * a0 + 2j * np.pi * hz[b] * d0)
                r = np.abs(np.abs(Ms[b] @ gv) - ys[b]) / ps[b]
                loss += float(np.sum(np.where(r <= 2.5, 0.5 * r * r, 2.5 * (r - 1.25))))
            cand_inits.append((loss, d0, a0))
        cand_inits.sort(key=lambda x: x[0])

        # Stage 2: Pilot Huber-GN to get strong warm start (D, A)
        _, D, A = cand_inits[0]
        D = np.clip(D - np.mean(D), -5.4, 5.4)
        D -= np.mean(D)
        A = np.clip(A, -0.78, 0.53)
        for _ in range(20):
            H = np.zeros((32, 32), dtype=np.float64)
            grad = np.zeros(32, dtype=np.float64)
            for b in range(3):
                f = hz[b]
                gv = np.exp((f / 0.4) * A + 2j * np.pi * f * D)
                z = Ms[b] @ gv
                amp = np.maximum(np.abs(z), 1e-12)
                res = (amp - ys[b]) / ps[b]
                ares = np.abs(res)
                w = np.where(ares <= 2.5, 1.0, 2.5 / np.maximum(ares, 1e-12))
                c = (np.conj(z) / amp)[:, None] * (Ms[b] * gv[None, :]) / ps[b]
                J = np.hstack([np.real(c * (2j * np.pi * f)), np.real(c * (f / 0.4))])
                Jw = J * w[:, None]
                H += Jw.T @ J
                grad += Jw.T @ res
            H[:16, :16] += 1e4 * np.ones((16, 16))
            H += 1e-4 * np.eye(32)
            step = -np.linalg.solve(H, grad)
            D = np.clip(D + step[:16], -5.49, 5.49); D -= np.mean(D)
            A = np.clip(A + step[16:], -0.79, 0.54)
            if np.linalg.norm(step) < 1e-7:
                break

        # Stage 3: Standard competent burst processing using Huber-IRLS linear baseline + slip search
        # (uses standard Huber M-estimation on each 7-shot burst instead of exact combinatorial adjacent-pair exclusion)
        B = burst.shape[1]
        j_vec = np.arange(7, dtype=np.float64) - 3.0
        X_base = np.column_stack([np.ones(7), j_vec])
        Mb_all = [burst[b] * kernel[b, bv[b], :][:, None, :] for b in range(3)]  # (B, 7, 16)

        def huber_fit_base(diff, sigma):
            # Robust Huber IRLS linear fit to diff = u + (j-3)*r
            beta = np.array([np.median(diff), 0.0], dtype=np.float64)
            for _ in range(8):
                r = diff - X_base @ beta
                ar = np.abs(r)
                delta = 2.0 * sigma
                w = np.where(ar <= delta, 1.0, delta / np.maximum(ar, 1e-12))
                Xw = X_base * w[:, None]
                beta = np.linalg.solve(Xw.T @ X_base + 1e-9 * np.eye(2), Xw.T @ diff)
                beta[0] = np.clip(beta[0], -0.03, 0.03)
                beta[1] = np.clip(beta[1], -0.01, 0.01)
            r = diff - X_base @ beta
            ar = np.abs(r) / sigma
            loss = float(np.sum(np.where(ar <= 2.0, 0.5 * ar * ar, 2.0 * (ar - 1.0))))
            return beta, loss, r

        for outer in range(4):
            # Identify best slip h and Huber baseline for each burst
            slips = np.zeros((3, B), dtype=np.int64)
            bases = np.zeros((3, B, 2), dtype=np.float64)
            for b in range(3):
                f = hz[b]
                gv = np.exp((f / 0.4) * A + 2j * np.pi * f * D)
                pred_cmd = np.abs(np.einsum("mjs,s->mj", Mb_all[b], gv))  # (B, 7)
                for m in range(B):
                    best_l = np.inf
                    best_h = 0
                    best_beta = np.zeros(2)
                    yb = fine[b, m]
                    for h in range(7):
                        p_rot = np.roll(pred_cmd[m], -h)  # slot j gets commanded (j+h)%7
                        beta, lval, _ = huber_fit_base(yb - p_rot, fs[b])
                        if lval < best_l:
                            best_l = lval
                            best_h = h
                            best_beta = beta
                    slips[b, m] = best_h
                    bases[b, m] = best_beta

            # Joint Huber-IRLS Gauss-Newton on pilots + aligned bursts
            for _ in range(8):
                H = np.zeros((32, 32), dtype=np.float64)
                grad = np.zeros(32, dtype=np.float64)
                for b in range(3):
                    f = hz[b]
                    gv = np.exp((f / 0.4) * A + 2j * np.pi * f * D)
                    # Pilots
                    z = Ms[b] @ gv
                    amp = np.maximum(np.abs(z), 1e-12)
                    res = (amp - ys[b]) / ps[b]
                    ares = np.abs(res)
                    w = np.where(ares <= 2.5, 1.0, 2.5 / np.maximum(ares, 1e-12))
                    c = (np.conj(z) / amp)[:, None] * (Ms[b] * gv[None, :]) / ps[b]
                    J = np.hstack([np.real(c * (2j * np.pi * f)), np.real(c * (f / 0.4))])
                    Jw = J * w[:, None]
                    H += Jw.T @ J
                    grad += Jw.T @ res
                    # Bursts
                    for m in range(B):
                        h = int(slips[b, m])
                        idx = (np.arange(7) + h) % 7
                        Mbm = Mb_all[b][m, idx, :]
                        zb = Mbm @ gv
                        ampb = np.maximum(np.abs(zb), 1e-12)
                        base = X_base @ bases[b, m]
                        resb = (ampb + base - fine[b, m]) / fs[b]
                        aresb = np.abs(resb)
                        wb = np.where(aresb <= 2.0, 1.0, 2.0 / np.maximum(aresb, 1e-12))
                        cb = (np.conj(zb) / ampb)[:, None] * (Mbm * gv[None, :]) / fs[b]
                        Jb = np.hstack([np.real(cb * (2j * np.pi * f)), np.real(cb * (f / 0.4))])
                        Jbw = Jb * wb[:, None]
                        H += Jbw.T @ Jb
                        grad += Jbw.T @ resb
                H[:16, :16] += 1e4 * np.ones((16, 16))
                H += 1e-4 * np.eye(32)
                step = -np.linalg.solve(H, grad)
                D = np.clip(D + step[:16], -5.49, 5.49); D -= np.mean(D)
                A = np.clip(A + step[16:], -0.79, 0.54)
                if np.linalg.norm(step) < 1e-7:
                    break
        D -= np.mean(D)
        return np.clip(D, -5.5, 5.5), np.clip(A, -0.8, 0.55)
''',
)
