#!/usr/bin/env bash
# Round 1 Control 5 (Strong Competent Baseline B):
# Exact encoder + exact Z + valid 3-capacity endpoint-balanced archive + BOTH uninterrupted AND stopped-replay protocols
# + inverse-ceiling block weighting, using a strong classical SEQUENTIAL 3-stage optimizer (optimize M1, freeze M1;
# optimize M2 for M1+M2, freeze M2; optimize M3 for M1+M2+M3) via alternating-cycle SA!
set -euo pipefail

cat << 'CPP' > /workspace/_ctrl5_helper.cpp
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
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

// Optimize single layer (status==1 in active matching, status==0 available unused, status==-1 frozen)
// minimizing ||prefix + sum_{status==1} V_i||^2
void opt_single_layer(
    const double* V, const double* prefix, int32_t N, int32_t D,
    const int32_t* s_arr, const int32_t* e_arr, int32_t R,
    int32_t* status, int32_t sa_steps, uint64_t seed
) {
    auto xorshift = [&seed]() -> uint64_t {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed;
    };
    auto rand_double = [&]() -> double {
        return (xorshift() >> 11) * (1.0 / 9007199254740992.0);
    };
    std::vector<int32_t> e_by_s(R, -1), e_by_e(R, -1);
    std::vector<std::vector<int32_t>> un_by_s(R);
    std::vector<double> S(prefix, prefix + D);
    for (int i = 0; i < N; ++i) {
        if (status[i] == 1) {
            e_by_s[s_arr[i]] = i; e_by_e[e_arr[i]] = i;
            const double* vi = V + i * D;
            for (int d = 0; d < D; ++d) S[d] += vi[d];
        } else if (status[i] == 0) {
            un_by_s[s_arr[i]].push_back(i);
        }
    }
    double cur = 0.0;
    for (int d = 0; d < D; ++d) cur += S[d] * S[d];
    double best = cur;
    std::vector<int32_t> best_st(status, status + N);
    std::vector<double> dV(D);
    std::vector<int32_t> out_a, in_b, vis_pos(R, -1), vis_nodes;
    double T0 = cur * 0.03 + 1e-6, T1 = cur * 1e-6 + 1e-9;
    double log_ratio = std::log(T1 / T0);
    for (int step = 0; step < sa_steps; ++step) {
        double T = (step < sa_steps * 8 / 10) ? T0 * std::exp(log_ratio * ((double)step / (sa_steps * 0.8))) : 0.0;
        int u0 = xorshift() % R;
        out_a.clear(); in_b.clear(); vis_nodes.clear();
        int u = u0; vis_pos[u0] = 0; vis_nodes.push_back(u0);
        int start_pos = -1;
        for (int len = 0; len <= R; ++len) {
            int ia = e_by_s[u];
            const auto& cands = un_by_s[u];
            if (cands.empty()) { start_pos = -1; break; }
            int ib = cands[xorshift() % cands.size()];
            out_a.push_back(ia); in_b.push_back(ib);
            int v = e_arr[ib];
            int ia_next = e_by_e[v];
            int u_next = s_arr[ia_next];
            if (vis_pos[u_next] != -1) { start_pos = vis_pos[u_next]; break; }
            vis_pos[u_next] = (int)out_a.size();
            vis_nodes.push_back(u_next);
            u = u_next;
        }
        for (int vn : vis_nodes) vis_pos[vn] = -1;
        if (start_pos < 0) continue;
        std::fill(dV.begin(), dV.end(), 0.0);
        for (int idx = start_pos; idx < (int)out_a.size(); ++idx) {
            const double* vin = V + in_b[idx] * D;
            const double* vout = V + out_a[idx] * D;
            for (int d = 0; d < D; ++d) dV[d] += vin[d] - vout[d];
        }
        double dot_dv = 0.0, dot_s = 0.0;
        for (int d = 0; d < D; ++d) { dot_dv += dV[d]*dV[d]; dot_s += S[d]*dV[d]; }
        double delta = dot_dv + 2.0 * dot_s;
        if ((delta < -1e-12) || (T > 0.0 && rand_double() < std::exp(-delta / T))) {
            for (int idx = start_pos; idx < (int)out_a.size(); ++idx) {
                int ia = out_a[idx], ib = in_b[idx];
                status[ia] = 0; status[ib] = 1;
                e_by_s[s_arr[ib]] = ib; e_by_e[e_arr[ib]] = ib;
                auto& vec = un_by_s[s_arr[ib]];
                for (size_t q = 0; q < vec.size(); ++q) {
                    if (vec[q] == ib) { vec[q] = vec.back(); vec.pop_back(); break; }
                }
                un_by_s[s_arr[ia]].push_back(ia);
            }
            for (int d = 0; d < D; ++d) S[d] += dV[d];
            cur += delta;
            if (cur < best) { best = cur; std::memcpy(best_st.data(), status, N * sizeof(int32_t)); }
        }
    }
    std::memcpy(status, best_st.data(), N * sizeof(int32_t));
}
}
CPP
g++ -O3 -std=c++17 -shared -fPIC /workspace/_ctrl5_helper.cpp -o /workspace/_ctrl5_helper.so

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
        lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), '_ctrl5_helper.so'))
        lib.lev_u8.argtypes = [ctypes.c_char_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int32]
        lib.lev_u8.restype = ctypes.c_int32
        lib.opt_single_layer.argtypes = [
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int32, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_uint64
        ]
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
        s_arr = np.ascontiguousarray(paths[:, 0], dtype=np.int32)
        e_arr = np.ascontiguousarray(paths[:, R - 1], dtype=np.int32)
        mult = n // R
        if not (np.all(np.bincount(s_arr, minlength=R) == mult) and np.all(np.bincount(e_arr, minlength=R) == mult)):
            return Z, np.arange(k, dtype=np.int64)
        # Build both protocols X = [uninterrupted, stopped]
        X = np.empty((2, n, 4, h, 2), dtype=np.float64)
        X[0] = Z
        for i in range(n):
            si = int(stop_idx[i])
            for j in range(h):
                X[1, i, :, j, :] = Z[i, :, j if j < si else si, :]
        mean_all = X.mean(axis=1, keepdims=True)
        std_all = np.maximum(0.15, X.std(axis=1, ddof=0, keepdims=True))
        inv_w = np.sqrt(np.array([1/0.0359**2, 1/0.0311**2, 1/0.0450**2, 1/0.0297**2]))[None, None, :, None, None]
        V = np.ascontiguousarray((((X - mean_all) / std_all) * inv_w).transpose(1, 2, 0, 3, 4).reshape(n, -1), dtype=np.float64)
        # Sequential 3-stage matching optimizer (greedy M1 -> M2 -> M3 without joint multi-layer swaps!)
        avail = np.ones(n, dtype=bool)
        layers = []
        prefix = np.zeros(V.shape[1], dtype=np.float64)
        for m in range(3):
            cost = np.full((R, R), 1e12)
            best_id = np.full((R, R), -1, dtype=np.int32)
            for i in range(n):
                if avail[i]:
                    u_i, v_i = int(s_arr[i]), int(e_arr[i])
                    if cost[u_i, v_i] > 1.0:
                        cost[u_i, v_i] = 0.0; best_id[u_i, v_i] = i
            ri, ci = linear_sum_assignment(cost)
            lay = best_id[ri, ci]
            status = np.where(avail, 0, -1).astype(np.int32)
            status[lay] = 1
            lib.opt_single_layer(
                V.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                prefix.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                n, V.shape[1],
                s_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                e_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                R, status.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                20000, 987654321 + m
            )
            lay = np.flatnonzero(status == 1)
            avail[lay] = False
            layers.append(lay)
            prefix = prefix + V[lay].sum(axis=0)
        return Z, np.concatenate(layers).astype(np.int64)
"""
idx = l_txt.rindex('        raise NotImplementedError')
l_path.write_text(l_txt[:idx] + l_impl, encoding='utf-8')
PY
