#!/usr/bin/env bash
# Control 5: very-strong-competent-baseline (exact encoder + exact Z + 10-restart C++ 1-swap over all 4 blocks)
set -euo pipefail
cat <<'EOF' > /workspace/_ctrl_ms1.cpp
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
extern "C" void opt_ms1(const double* X, int n, int d, int k, int restarts, int* out_ids) {
    std::vector<double> norms(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int c = 0; c < d; ++c) s += X[i*d+c]*X[i*d+c];
        norms[i] = s;
    }
    std::vector<double> G(n * n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int j = i; j < n; ++j) {
            double s = 0.0;
            for (int c = 0; c < d; ++c) s += X[i*d+c]*X[j*d+c];
            G[i*n+j] = G[j*n+i] = s;
        }
    uint64_t seed = 0x9e3779b97f4a7c15ULL ^ (uint64_t)(n * 131 + k * 17 + d);
    auto xorshift = [&]() -> uint64_t { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed; };
    double best_obj = 1e30;
    std::vector<int> best_sel(k), in_idx(k), out_idx(n - k);
    std::vector<double> dot_sum(n);
    for (int r = 0; r < restarts; ++r) {
        std::vector<int> perm(n);
        for (int i = 0; i < n; ++i) perm[i] = i;
        for (int i = n - 1; i > 0; --i) std::swap(perm[i], perm[xorshift() % (i + 1)]);
        for (int i = 0; i < k; ++i) in_idx[i] = perm[i];
        for (int i = k; i < n; ++i) out_idx[i - k] = perm[i];
        std::fill(dot_sum.begin(), dot_sum.end(), 0.0);
        for (int a = 0; a < k; ++a) {
            const double* gu = &G[in_idx[a]*n];
            for (int i = 0; i < n; ++i) dot_sum[i] += gu[i];
        }
        double obj = 0.0;
        for (int a = 0; a < k; ++a) obj += dot_sum[in_idx[a]];
        while (true) {
            double best_d = -1e-10; int bi = -1, bj = -1;
            for (int a = 0; a < k; ++a) {
                int u = in_idx[a]; double base = norms[u] - 2.0 * dot_sum[u];
                const double* gu = &G[u * n];
                for (int b = 0; b < n - k; ++b) {
                    int v = out_idx[b];
                    double delta = base + norms[v] + 2.0 * dot_sum[v] - 2.0 * gu[v];
                    if (delta < best_d) { best_d = delta; bi = a; bj = b; }
                }
            }
            if (bi >= 0) {
                int u = in_idx[bi], v = out_idx[bj];
                in_idx[bi] = v; out_idx[bj] = u;
                const double* gu = &G[u * n]; const double* gv = &G[v * n];
                for (int i = 0; i < n; ++i) dot_sum[i] += gv[i] - gu[i];
                obj += best_d;
            } else break;
        }
        if (obj < best_obj) { best_obj = obj; best_sel = in_idx; }
    }
    for (int i = 0; i < k; ++i) out_ids[i] = best_sel[i];
}
EOF
g++ -O3 -std=c++17 -shared -fPIC /workspace/_ctrl_ms1.cpp -o /workspace/_ctrl_ms1.so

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
        lib = ctypes.CDLL(os.path.join(os.path.dirname(__file__), '_ctrl_ms1.so'))
        lib.lev_dist.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        lib.lev_dist.restype = ctypes.c_int
        lib.opt_ms1.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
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
        x = z.reshape(n, 4, 2 * h)
        s = (x - x.mean(0, keepdims=True)) / np.maximum(0.15, x.std(0, ddof=0, keepdims=True))
        xf = np.ascontiguousarray(s.reshape(n, -1), dtype=np.float64)
        out = np.empty(k, dtype=np.int32)
        lib.opt_ms1(xf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), n, xf.shape[1], int(k), 10, out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
        return z, out.astype(np.int64)'''
)
open('/workspace/labels.py', 'w').write(ltxt)
PY
