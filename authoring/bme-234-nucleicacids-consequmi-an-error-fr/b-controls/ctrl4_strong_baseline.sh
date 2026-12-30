#!/usr/bin/env bash
# Control 4: strong-competent-baseline (exact encoder + exact Z + greedy herding + exhaustive 1-swap over all 4 blocks)
set -euo pipefail
cat <<'EOF' > /workspace/_ctrl_lev.cpp
#include <algorithm>
#include <cstdint>
#include <vector>
extern "C" int lev_dist(const uint8_t* a, int n, const uint8_t* b, int m) {
    if (n <= 0) return m > 0 ? m : 0;
    if (m <= 0) return n;
    if (n < m) { std::swap(a, b); std::swap(n, m); }
    std::vector<int> prev(m + 1), cur(m + 1);
    for (int j = 0; j <= m; ++j) prev[j] = j;
    for (int i = 1; i <= n; ++i) {
        cur[0] = i; uint8_t ai = a[i - 1];
        for (int j = 1; j <= m; ++j)
            cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ai != b[j - 1])});
        prev.swap(cur);
    }
    return prev[m];
}
EOF
g++ -O3 -std=c++17 -shared -fPIC /workspace/_ctrl_lev.cpp -o /workspace/_ctrl_lev.so

python3 - <<'PY'
ftxt = open('/workspace/features.py').read()
ftxt = ftxt.replace(
    '        raise NotImplementedError',
    '''        f = np.asarray(sample.features, dtype=np.float64)
        rev = f[:, [8, 0, 1, 2, 3]]
        fwd = f[:, [9, 4, 5, 6, 7]]
        sup = 2.0 * (fwd + rev) + np.minimum(fwd, rev)
        return sup / np.sum(sup, axis=1, keepdims=True)'''
)
open('/workspace/features.py', 'w').write(ftxt)

ltxt = open('/workspace/labels.py').read()
ltxt = ltxt.replace(
    '        raise NotImplementedError',
    '''        import ctypes, os
        lib = ctypes.CDLL(os.path.join(os.path.dirname(__file__), '_ctrl_lev.so'))
        lib.lev_dist.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        lib.lev_dist.restype = ctypes.c_int
        h = len(depths)
        b, width = gapped.shape
        n = (b - 1) // h
        seqs = [(''.join(row).replace('*', '')).encode('ascii') for row in gapped]
        fseq = seqs[-1]
        lenf = len(fseq)
        cache = {}
        def gl(x, y):
            if x == y: return 0
            key = (x, y) if x < y else (y, x)
            v = cache.get(key)
            if v is None:
                v = int(lib.lev_dist(x, len(x), y, len(y)))
                cache[key] = v
            return v
        e = np.empty((n, h), dtype=np.float64)
        t = np.empty((n, h), dtype=np.float64)
        l = np.empty((n, h), dtype=np.float64)
        for i in range(n):
            base = i * h
            for j in range(h):
                s = seqs[base + j]
                nxt = seqs[base + j + 1] if j + 1 < h else fseq
                e[i, j] = gl(s, fseq)
                t[i, j] = gl(s, nxt)
                l[i, j] = len(s) - lenf
        q = 1.0 - np.asarray(confidence[:-1], dtype=np.float64).reshape(n, h, width)
        u = np.log1p(q.sum(axis=2))
        v = np.log1p((q * q).sum(axis=2))
        mu = u.mean(axis=0, keepdims=True)
        sig = u.std(axis=0, ddof=0, keepdims=True)
        w = 1.0 / (1.0 + np.exp((u - mu) / np.maximum(sig, 0.05)))
        z = np.empty((n, 4, h, 2), dtype=np.float64)
        z[:, 0, :, 0] = w * np.log1p(e)
        z[:, 0, :, 1] = w * (e == 0)
        z[:, 1, :, 0] = w * np.arcsinh(l)
        z[:, 1, :, 1] = w * np.log1p(np.abs(l))
        z[:, 2, :, 0] = w * np.log1p(t)
        z[:, 2, :, 1] = w * (t == 0)
        z[:, 3, :, 0] = u
        z[:, 3, :, 1] = v
        # Strong competent baseline: greedy herding + exhaustive 1-swap over all 4 standardized blocks
        x = z.reshape(n, 4, 2 * h)
        s = (x - x.mean(0, keepdims=True)) / np.maximum(0.15, x.std(0, ddof=0, keepdims=True))
        xf = s.reshape(n, -1)
        sel = np.zeros(n, dtype=bool)
        cur = np.zeros(xf.shape[1], dtype=np.float64)
        for _ in range(k):
            avail = np.flatnonzero(~sel)
            c = xf[avail] + cur
            idx = avail[int(np.argmin(np.einsum('ij,ij->i', c, c)))]
            sel[idx] = True
            cur += xf[idx]
        while True:
            si = np.flatnonzero(sel); oi = np.flatnonzero(~sel)
            Xi, Xj = xf[si], xf[oi]
            ni = np.einsum('ij,ij->i', Xi, Xi); nj = np.einsum('ij,ij->i', Xj, Xj)
            delta = (ni[:, None] - 2 * (Xi @ cur)[:, None]) + (nj[None, :] + 2 * (Xj @ cur)[None, :]) - 2 * (Xi @ Xj.T)
            fb = int(np.argmin(delta))
            if delta.ravel()[fb] < -1e-12:
                bi, bj = divmod(fb, len(oi))
                sel[si[bi]] = False; sel[oi[bj]] = True
                cur += xf[oi[bj]] - xf[si[bi]]
            else:
                break
        return z, np.flatnonzero(sel).astype(np.int64)'''
)
open('/workspace/labels.py', 'w').write(ltxt)
PY
