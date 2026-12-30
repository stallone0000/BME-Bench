"""Control 5: Ultra-strong competent baseline.
Exact frames/carriers/compound, multi-band pilot init + Huber-GN,
EXACT combinatorial 7x7 search over circular slip h in {0..6} and adjacent outlier pair (k, (k+1)%7),
constant baseline offset u removal (omitting the linear ramp (j-3)*r),
and joint inverse-variance Gauss-Newton over pilots + clean burst slots.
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

        # Stage 1: Per-band spectral phase retrieval + Huber alt-proj + multi-freq unwrapping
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

        _, D, A = cand_inits[0]
        D = np.clip(D - np.mean(D), -5.4, 5.4); D -= np.mean(D)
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

        # Stage 2: Exact 7x7 combinatorial (slip h, adjacent pair k) with CONSTANT offset u (ignoring linear ramp r)
        B = burst.shape[1]
        Mb_all = [burst[b] * kernel[b, bv[b], :][:, None, :] for b in range(3)]
        GOOD_IDX = np.array([[j for j in range(7) if j != k and j != (k + 1) % 7] for k in range(7)], dtype=np.int64)
        ROT_IDX = np.array([[(j + h) % 7 for j in range(7)] for h in range(7)], dtype=np.int64)

        for outer in range(4):
            best_h = np.zeros((3, B), dtype=np.int64)
            best_k = np.zeros((3, B), dtype=np.int64)
            for b in range(3):
                f = hz[b]
                gv = np.exp((f / 0.4) * A + 2j * np.pi * f * D)
                pred_cmd = np.abs(np.einsum("mjs,s->mj", Mb_all[b], gv))  # (B, 7)
                # pred_rot: (B, 7_h, 7_j)
                pred_rot = pred_cmd[:, ROT_IDX]
                # diff: (B, 7_h, 7_j)
                diff = fine[b][:, None, :] - pred_rot
                # Evaluate all 7 adjacent masks: (B, 7_h, 7_k, 5)
                d5 = diff[:, :, GOOD_IDX]
                # Project out ONLY constant offset u (mean of 5 clean slots), ignoring ramp r!
                u_est = np.clip(d5.mean(axis=-1, keepdims=True), -0.03, 0.03)
                sse = np.sum((d5 - u_est) ** 2, axis=-1)  # (B, 7_h, 7_k)
                flat_idx = np.argmin(sse.reshape(B, 49), axis=1)
                best_h[b] = flat_idx // 7
                best_k[b] = flat_idx % 7

            # Joint Gauss-Newton projecting out constant offset u on the 5 selected clean slots
            for _ in range(8):
                H = np.zeros((32, 32), dtype=np.float64)
                grad = np.zeros(32, dtype=np.float64)
                for b in range(3):
                    f = hz[b]
                    gv = np.exp((f / 0.4) * A + 2j * np.pi * f * D)
                    # Pilots (inliers within 3.5*ps)
                    z = Ms[b] @ gv
                    amp = np.maximum(np.abs(z), 1e-12)
                    res = (amp - ys[b]) / ps[b]
                    inlier = np.abs(res) <= 3.5
                    c = (np.conj(z[inlier]) / amp[inlier])[:, None] * (Ms[b][inlier] * gv[None, :]) / ps[b]
                    J = np.hstack([np.real(c * (2j * np.pi * f)), np.real(c * (f / 0.4))])
                    H += J.T @ J
                    grad += J.T @ res[inlier]
                    # Bursts (constant-offset projected on 5 clean slots)
                    for m in range(B):
                        g_slots = GOOD_IDX[best_k[b, m]]
                        cmd_slots = (g_slots + best_h[b, m]) % 7
                        Mbm = Mb_all[b][m, cmd_slots, :]
                        zb = Mbm @ gv
                        ampb = np.maximum(np.abs(zb), 1e-12)
                        resb = (ampb - fine[b, m, g_slots]) / fs[b]
                        resb -= resb.mean()  # constant offset projection only
                        cb = (np.conj(zb) / ampb)[:, None] * (Mbm * gv[None, :]) / fs[b]
                        Jb = np.hstack([np.real(cb * (2j * np.pi * f)), np.real(cb * (f / 0.4))])
                        Jb -= Jb.mean(axis=0, keepdims=True)
                        H += Jb.T @ Jb
                        grad += Jb.T @ resb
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
