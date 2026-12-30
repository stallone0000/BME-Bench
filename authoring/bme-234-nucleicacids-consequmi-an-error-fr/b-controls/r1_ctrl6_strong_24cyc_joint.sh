#!/usr/bin/env bash
# Round 1 Control 6 (Strong Competent Baseline C):
# Exact encoder + exact Z + valid 3-capacity endpoint-balanced archive + BOTH uninterrupted AND stopped-replay protocols
# + joint 3-layer exact 2-cycle & 4-cycle steepest-descent local search (classic matching swap heuristic without general alternating cycles/SA).
set -euo pipefail

cat << 'CPP' > /workspace/_ctrl6_helper.cpp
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
g++ -O3 -std=c++17 -shared -fPIC /workspace/_ctrl6_helper.cpp -o /workspace/_ctrl6_helper.so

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
        from scipy.optimize import linear_sum_assignment
        lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), '_ctrl6_helper.so'))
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
        stop_idx = np.full(n, h - 1, dtype=np.int64)
        cache_F = {F: 0}
        cache_P = {}
        for i in range(n):
            seqs = [ungapped[i * h + j] for j in range(h)]
            for j in range(1, h):
                if seqs[j] == seqs[j - 1]:
                    stop_idx[i] = j; break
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
        paths = getattr(self, 'paths', None)
        if paths is None:
            return Z, np.arange(k, dtype=np.int64)
        R = paths.shape[1]
        if k != 3 * R or n % R != 0:
            return Z, np.arange(k, dtype=np.int64)
        s_arr = np.asarray(paths[:, 0], dtype=np.int64)
        e_arr = np.asarray(paths[:, R - 1], dtype=np.int64)
        mult = n // R
        if not (np.all(np.bincount(s_arr, minlength=R) == mult) and np.all(np.bincount(e_arr, minlength=R) == mult)):
            return Z, np.arange(k, dtype=np.int64)
        X = np.empty((2, n, 4, h, 2), dtype=np.float64)
        X[0] = Z
        for i in range(n):
            si = int(stop_idx[i])
            for j in range(h):
                X[1, i, :, j, :] = Z[i, :, j if j < si else si, :]
        mean_all = X.mean(axis=1, keepdims=True)
        std_all = np.maximum(0.15, X.std(axis=1, ddof=0, keepdims=True))
        W = np.array([1.0, 0.90, 1.0, 1.33], dtype=np.float64)[None, None, :, None, None]
        V = (((X - mean_all) / std_all) * W).transpose(1, 2, 0, 3, 4).reshape(n, -1)
        avail = np.ones(n, dtype=bool)
        assign = np.full(n, 3, dtype=np.int64)
        for m in range(3):
            cost = np.full((R, R), 1e12)
            best_id = np.full((R, R), -1, dtype=np.int64)
            for i in range(n):
                if avail[i]:
                    u_i, v_i = int(s_arr[i]), int(e_arr[i])
                    if cost[u_i, v_i] > 1.0:
                        cost[u_i, v_i] = 0.0; best_id[u_i, v_i] = i
            ri, ci = linear_sum_assignment(cost)
            lay = best_id[ri, ci]
            avail[lay] = False; assign[lay] = m
        S = np.array([V[assign == m].sum(axis=0) for m in range(3)])
        P1, P2, P3 = S[0].copy(), (S[0] + S[1]).copy(), (S[0] + S[1] + S[2]).copy()
        for _ in range(25):
            imp = False
            for a in range(3):
                for b_lay in range(a + 1, 4):
                    c1 = (1 if a == 0 else 0) - (1 if b_lay == 0 else 0)
                    c2 = (1 if a <= 1 else 0) - (1 if b_lay <= 1 else 0)
                    c3 = (1 if a <= 2 else 0) - (1 if b_lay <= 2 else 0)
                    A = c1 * c1 + 0.5 * c2 * c2 + (1.0 / 3.0) * c3 * c3
                    G = 2.0 * (c1 * P1 + 0.5 * c2 * P2 + (1.0 / 3.0) * P3)
                    lay_a = np.flatnonzero(assign == a)
                    cand_b = np.flatnonzero(assign == b_lay)
                    a_by_e = {int(e_arr[i]): int(i) for i in lay_a}
                    b_by_s = [[] for _ in range(R)]
                    for j in cand_b:
                        b_by_s[int(s_arr[j])].append(int(j))
                    gV = V @ G
                    for i in lay_a:
                        if assign[i] != a: continue
                        si, ei = int(s_arr[i]), int(e_arr[i])
                        bd = -1e-10; bm = None
                        for j in b_by_s[si]:
                            if assign[j] != b_lay: continue
                            ej = int(e_arr[j])
                            if ej == ei:
                                dV = V[j] - V[i]
                                dl = A * float(np.dot(dV, dV)) + float(gV[j] - gV[i])
                                if dl < bd: bd = dl; bm = (2, i, j)
                            else:
                                kk = a_by_e.get(ej, -1)
                                if kk < 0 or assign[kk] != a or kk == i: continue
                                sk = int(s_arr[kk])
                                for ll in b_by_s[sk]:
                                    if assign[ll] == b_lay and int(e_arr[ll]) == ei and ll != j:
                                        dV = (V[j] + V[ll]) - (V[i] + V[kk])
                                        dl = A * float(np.dot(dV, dV)) + float(gV[j] + gV[ll] - gV[i] - gV[kk])
                                        if dl < bd: bd = dl; bm = (4, i, kk, j, ll)
                        if bm is not None:
                            if bm[0] == 2:
                                _, i1, j1 = bm
                                dV = V[j1] - V[i1]
                                assign[i1] = b_lay; assign[j1] = a; a_by_e[ei] = j1
                            else:
                                _, i1, k1, j1, l1 = bm
                                dV = (V[j1] + V[l1]) - (V[i1] + V[k1])
                                assign[i1] = b_lay; assign[k1] = b_lay; assign[j1] = a; assign[l1] = a
                                a_by_e[int(e_arr[j1])] = j1; a_by_e[int(e_arr[l1])] = l1
                            P1 = P1 + c1 * dV; P2 = P2 + c2 * dV; P3 = P3 + c3 * dV
                            G = 2.0 * (c1 * P1 + 0.5 * c2 * P2 + (1.0 / 3.0) * P3)
                            gV = V @ G; imp = True
            if not imp: break
        return Z, np.concatenate([np.flatnonzero(assign == m) for m in range(3)]).astype(np.int64)
"""
idx = l_txt.rindex('        raise NotImplementedError')
l_path.write_text(l_txt[:idx] + l_impl, encoding='utf-8')
PY
