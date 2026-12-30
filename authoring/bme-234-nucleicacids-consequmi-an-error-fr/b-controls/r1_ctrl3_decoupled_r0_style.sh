#!/usr/bin/env bash
# Round 1 Control 3: Archived Round-0 winning strategy (exact encoder + exact Z + unconstrained 1-swap subset optimization,
# ignoring Round-1 3-capacity nested endpoint matching & stopped replay)
set -euo pipefail

cat << 'CPP' > /workspace/_ctrl3_helper.cpp
#include <algorithm>
#include <cstdint>
#include <vector>

extern "C" {
int32_t lev_u8(const uint8_t* a, int32_t n, const uint8_t* b, int32_t m) {
    if (n < m) { std::swap(a, b); std::swap(n, m); }
    if (m == 0) return n;
    std::vector<int32_t> prev(m + 1), curr(m + 1);
    for (int32_t j = 0; j <= m; ++j) prev[j] = j;
    for (int32_t i = 1; i <= n; ++i) {
        curr[0] = i;
        uint8_t ca = a[i - 1];
        for (int32_t j = 1; j <= m; ++j) {
            int32_t cost = (ca == b[j - 1]) ? 0 : 1;
            int32_t v = prev[j] + 1;
            if (curr[j - 1] + 1 < v) v = curr[j - 1] + 1;
            if (prev[j - 1] + cost < v) v = prev[j - 1] + cost;
            curr[j] = v;
        }
        std::swap(prev, curr);
    }
    return prev[m];
}
}
CPP
g++ -O3 -std=c++17 -shared -fPIC /workspace/_ctrl3_helper.cpp -o /workspace/_ctrl3_helper.so

python3 - << 'PY'
from pathlib import Path

f_path = Path('/workspace/features.py')
f_txt = f_path.read_text(encoding='utf-8')
f_impl = """        f = np.asarray(sample.features, dtype=np.float64)
        r_c = f[:, [8, 0, 1, 2, 3]]
        f_c = f[:, [9, 4, 5, 6, 7]]
        sup = 2.0 * (f_c + r_c) + np.minimum(f_c, r_c)
        return sup / sup.sum(axis=1, keepdims=True)
"""
idx = f_txt.rindex('        raise NotImplementedError')
f_path.write_text(f_txt[:idx] + f_impl, encoding='utf-8')

l_path = Path('/workspace/labels.py')
l_txt = l_path.read_text(encoding='utf-8')
l_impl = """        import ctypes, os
        lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), '_ctrl3_helper.so'))
        lib.lev_u8.argtypes = [ctypes.c_char_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int32]
        lib.lev_u8.restype = ctypes.c_int32
        def lev(a, b):
            return 0 if a == b else int(lib.lev_u8(a, len(a), b, len(b)))
        h = len(depths)
        n = (gapped.shape[0] - 1) // h
        ungapped = [''.join(row[row != '*']).encode('ascii') for row in gapped]
        F = ungapped[-1]
        lenF = len(F)
        q = 1.0 - np.asarray(confidence[:-1], dtype=np.float64)
        u = np.log1p(q.sum(axis=1)).reshape(n, h)
        v = np.log1p((q * q).sum(axis=1)).reshape(n, h)
        mu = u.mean(axis=0, keepdims=True)
        sig = np.maximum(u.std(axis=0, ddof=0, keepdims=True), 0.05)
        w = 1.0 / (1.0 + np.exp((u - mu) / sig))
        Z = np.empty((n, 4, h, 2), dtype=np.float64)
        cache_F = {F: 0}
        cache_P = {}
        for i in range(n):
            seqs = [ungapped[i * h + j] for j in range(h)]
            for j in range(h):
                S = seqs[j]
                B = seqs[j + 1] if j < h - 1 else F
                e = cache_F.get(S)
                if e is None:
                    e = lev(S, F); cache_F[S] = e
                if S == B: t = 0
                elif j == h - 1: t = e
                else:
                    key = (S, B) if S <= B else (B, S)
                    t = cache_P.get(key)
                    if t is None: t = lev(S, B); cache_P[key] = t
                l = len(S) - lenF
                wi = w[i, j]
                Z[i, 0, j, 0] = wi * np.log1p(e)
                Z[i, 0, j, 1] = wi if e == 0 else 0.0
                Z[i, 1, j, 0] = wi * np.arcsinh(l)
                Z[i, 1, j, 1] = wi * np.log1p(abs(l))
                Z[i, 2, j, 0] = wi * np.log1p(t)
                Z[i, 2, j, 1] = wi if t == 0 else 0.0
                Z[i, 3, j, 0] = u[i, j]
                Z[i, 3, j, 1] = v[i, j]
        # Round-0 strategy: unconstrained k-subset 1-swap optimization on Z (ignores self.paths & stopped replay)
        mean_all = Z.mean(axis=0, keepdims=True)
        std_all = np.maximum(0.15, Z.std(axis=0, ddof=0, keepdims=True))
        V = ((Z - mean_all) / std_all).reshape(n, -1)
        chosen = np.arange(k, dtype=np.int64)
        in_set = np.zeros(n, dtype=bool); in_set[chosen] = True
        S_vec = V[chosen].sum(axis=0)
        for _ in range(15):
            improved = False
            for idx_pos in range(k):
                i_out = int(chosen[idx_pos])
                S_rem = S_vec - V[i_out]
                cands = np.flatnonzero(~in_set)
                if len(cands) == 0: break
                # Pick cand minimizing ||S_rem + V[c]||^2
                norms = np.sum((S_rem[None, :] + V[cands]) ** 2, axis=1)
                best_j = int(cands[int(np.argmin(norms))])
                if float(norms.min()) < float(np.dot(S_vec, S_vec)) - 1e-12:
                    in_set[i_out] = False; in_set[best_j] = True
                    chosen[idx_pos] = best_j
                    S_vec = S_rem + V[best_j]
                    improved = True
            if not improved: break
        return Z, chosen
"""
idx = l_txt.rindex('        raise NotImplementedError')
l_path.write_text(l_txt[:idx] + l_impl, encoding='utf-8')
PY
