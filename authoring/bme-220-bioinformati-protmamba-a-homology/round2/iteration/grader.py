from pathlib import Path
a=Path(__file__).resolve().parents[2]
n=a.name
t=a.parents[2]/'tasks'/n
s=(a.parents[2]/'easy-pool'/(n+'__round-1')/'tests/verify_b.py').read_text()
s=s.replace('SOFT_DEADLINE_SEC = 565.0','SOFT_DEADLINE_SEC = RUNTIME_LIMIT_SEC')
s=s.replace('    for t in range(N):\n        At', '''    W = np.empty_like(U)
    live = np.zeros_like(v)
    # The next token after each distinct checkpoint changes link mode.
    full = np.searchsorted(meta["K_idx"], np.arange(N), side="left") % 2 == 1
    full[meta["M_idx"]] = True
    events = (Q != P).reshape(N, 6, 2).sum(axis=2)
    prefix = np.vstack([np.zeros(6), events.cumsum(axis=0)])
    burst = int((prefix[1:] - prefix[np.maximum(np.arange(N)-7,0)]).max())
    for t in range(N):
        At''').replace('        r = (C[t] * v)', '''        live = At * live + Bt * (dQ[t] if full[t] else dP[t])
        W[t] = live
        r = (C[t] * live)''')
s=s.replace('    max_exc = max(max_u, max_v, max_z)','''    max_w = float(np.max(np.abs(W)))
    all_finite = bool(all_finite and np.isfinite(W).all())
    max_exc = max(max_u, max_v, max_w, max_z)''').replace('"max_abs_Z": max_z,','"max_abs_Z": max_z, "max_abs_W": max_w, "burst": burst,')
i=s.index('    switch_err =')
j=s.index('    # 4. Shared',i)
s=s[:i]+'''    switch_err = 0.5 * (np.mean((U[K_idx] - W[K_idx]) ** 2)
                        +np.mean((V[K_idx] - W[K_idx]) ** 2))

    def delayed(first, state):
        q = np.arange(first, N, 16)
        recent = W[q-16].copy()
        valid = q >= 48
        recent[valid] -= 0.4 * W[q[valid]-48]
        direct = np.sum(C[q] * state[q-16], axis=(1,2)) * INV_SQRT12
        drift = np.sum(B[q] * recent, axis=(1,2)) * INV_SQRT12
        return float(np.mean(direct**2 + drift**2) / 2)
    preview_err = delayed(27, U)
    full_err = delayed(35, V)

'''+s[j:]
s=s.replace(' + np.sum(Z ** 2, axis=1)) / 78.0',' + np.sum(W ** 2, axis=(1, 2)) + np.sum(Z ** 2, axis=1)) / 114.0').replace('    handoff_err =','    h = h.copy()\n    h[K_idx] += 0.5\n    handoff_err =')
import re
s=re.sub(r'if not (rep\w*)\["all_finite"\]',r'if \1["burst"] > 2:\n                errs.append(f\x22refinement burst {\1[\x27burst\x27]} > 2\x22)\n            if not \1["all_finite"]'.replace(r'\x22','"').replace(r'\x27',"'"),s)
s=s.replace('                if rep["burst"] > 2:\n                errs.append', '                if rep["burst"] > 2:\n                    errs.append').replace('            if not rep["all_finite"] or max_exc', '                if not rep["all_finite"] or max_exc')
s=s.replace('"metrics": metrics,','"metrics": metrics,\n                    "burst": rep["burst"],\n                    "archive_sha256": sha256_bytes(blob),')
s=s.replace('1.29e-13','1.25e-7').replace('1.30e-13','1.25e-7').replace('1.33e-13','1.30e-7').replace('1.34e-13','1.30e-7')
compile(s,'grader','exec')
(t/'tests/verify_b.py').write_text(s)
