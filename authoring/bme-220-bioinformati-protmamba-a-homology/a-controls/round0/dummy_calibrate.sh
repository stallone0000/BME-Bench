#!/bin/bash
set -eu
cd /workspace/core
sed -i '/^def pack(/q' fim.py
cat >>fim.py <<'PY'
    """Return token IDs and original positions as contiguous int64 vectors."""
    from .utils import tokenizer
    raw = tokenizer(rows, concatenate=True)[0].tolist()
    tuples = []
    windows = {}
    cursor = 0
    for row, row_spans in zip(rows, spans):
        clen = len(row.replace("-", ""))
        end = cursor + 1 + clen
        tuples.append((cursor, end))
        windows[cursor] = [(cursor + 1 + a, cursor + 1 + b) for (a, b) in row_spans]
        cursor = end
    batch = SpanBatch(max_patches=5, add_position_ids=True)
    batch.windows = windows
    ids, pos = batch.apply(raw, tuples)
    return np.ascontiguousarray(ids, dtype=np.int64), np.ascontiguousarray(pos, dtype=np.int64)

PY
sed -i '/^def compress(/q' modules.py
cat >>modules.py <<'PY'
    """Return the packed activation archive as bytes."""
    _ = calibrate(ids, positions, key)  # dummy call!
    rng = np.random.Generator(np.random.PCG64(key))
    emb = rng.standard_normal((38, 16))
    pemb = rng.standard_normal((1025, 16))
    z = np.concatenate([emb[ids], pemb[positions]], axis=-1)
    z[2:] += 0.23 * z[:-2].copy()
    z[1:] -= 0.41 * z[:-1].copy()
    h = (z @ (rng.standard_normal((32, LANES * 8)) / 6)).reshape(-1, LANES, 8)
    x = 6.9 * np.tanh(h[..., :1])
    a = np.exp(-np.exp(0.65 * np.tanh(h[..., 1:2])) * [0.24, 0.045, 0.007])
    b = h[..., 2:5]
    c = h[..., 5:]
    for v in (b, c):
        v /= np.maximum(1.e-10, np.linalg.norm(v, axis=-1, keepdims=True))
    cal_self = np.ascontiguousarray(np.concatenate([x, a, b, c], axis=-1))
    return _solve_cal(cal_self, ids, (1.0, 1.0, 1.2, 12.0, 20.0), 25)

def _encode_q_to_bytes(Q):
    N = Q.shape[0]
    n_tiles = (N + 31) // 32
    out = bytearray(n_tiles * LANES * 19)
    pos = 0
    for tile in range(n_tiles):
        t0 = tile * 32
        t1 = min(N, t0 + 32)
        live = t1 - t0
        for l in range(LANES):
            nibs = [0] * 32
            refs = []
            for o in range(live):
                val = Q[t0 + o, l]
                iv = int(np.floor(val))
                if abs(val - (iv + 0.5)) < 1e-6:
                    refs.append(o)
                nibs[o] = iv & 0x0F
            for bi in range(16):
                out[pos + bi] = (nibs[2 * bi] & 0x0F) | ((nibs[2 * bi + 1] & 0x0F) << 4)
            w = len(refs)
            for j, off in enumerate(refs):
                w |= (off << (3 + 5 * j))
            out[pos + 16] = w & 0xFF
            out[pos + 17] = (w >> 8) & 0xFF
            out[pos + 18] = (w >> 16) & 0xFF
            pos += 19
    return bytes(out)

def _extract_flags(ids):
    N = len(ids)
    is_mp = np.zeros(N, dtype=np.uint8)
    is_ho = np.zeros(N, dtype=np.uint8)
    in_app = False
    for t, tok in enumerate(ids.tolist()):
        if tok == 0:
            if t > 0:
                is_ho[t - 1] = 1
            in_app = False
        elif tok == 2:
            in_app = True
        elif in_app and 4 <= tok <= 28:
            is_mp[t - 1] = 1
    is_ho[N - 1] = 1
    return is_mp, is_ho

_LIB = None
def _get_lib():
    global _LIB
    if _LIB is None:
        import ctypes, os
        so_path = os.path.join(os.path.dirname(__file__), "_ctrl.so")
        _LIB = ctypes.CDLL(so_path)
        _LIB.solve_lane_beam.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
        ]
    return _LIB

def _solve_cal(cal, ids, w, beam):
    import ctypes
    lib = _get_lib()
    N = cal.shape[0]
    is_mp, is_ho = _extract_flags(ids)
    Q = np.zeros((N, LANES), dtype=np.float64)
    for l in range(LANES):
        X = np.ascontiguousarray(cal[:, l, 0], dtype=np.float64)
        A = np.ascontiguousarray(cal[:, l, 1:4], dtype=np.float64)
        B = np.ascontiguousarray(cal[:, l, 4:7], dtype=np.float64)
        C = np.ascontiguousarray(cal[:, l, 7:10], dtype=np.float64)
        qo = np.zeros(N, dtype=np.float64)
        lib.solve_lane_beam(
            N,
            X.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            A.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            B.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            C.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            is_mp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            is_ho.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w[0], w[1], w[2], w[3], w[4], beam,
            qo.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        Q[:, l] = qo
    return _encode_q_to_bytes(Q)

PY
g++ -O3 -shared -fPIC -x c++ - -o _ctrl.so <<'CPP'
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <array>

extern "C" {

void solve_lane_beam(
    int N,
    const double* X,
    const double* A,
    const double* B,
    const double* C,
    const uint8_t* is_mp,
    const uint8_t* is_ho,
    double w0, double w1, double w2, double wr, double wh,
    int beam_width,
    double* Q_out
) {
    struct Node {
        double e0, e1, e2;
        double cum_cost;
        int k_used;
        int parent;
        double q_val;
    };

    std::vector<std::vector<Node>> layers(N + 1);
    layers[0].push_back({0.0, 0.0, 0.0, 0.0, 0, -1, 0.0});

    for (int t = 0; t < N; ++t) {
        bool tile_start = (t % 32 == 0);
        double x = X[t];
        double lo = std::floor(x);
        double hi = std::ceil(x);
        bool has_half = (lo < hi);
        double a0 = A[3*t+0], a1 = A[3*t+1], a2 = A[3*t+2];
        double b0 = B[3*t+0], b1 = B[3*t+1], b2 = B[3*t+2];
        double c0 = C[3*t+0], c1 = C[3*t+1], c2 = C[3*t+2];
        double m00 = w0 + (is_ho[t] ? wh : 0.0) + (is_mp[t] ? wr*c0*c0 : 0.0);
        double m01 = (is_mp[t] ? wr*c0*c1 : 0.0);
        double m02 = (is_mp[t] ? wr*c0*c2 : 0.0);
        double m11 = w1 + (is_ho[t] ? wh : 0.0) + (is_mp[t] ? wr*c1*c1 : 0.0);
        double m12 = (is_mp[t] ? wr*c1*c2 : 0.0);
        double m22 = w2 + (is_ho[t] ? wh : 0.0) + (is_mp[t] ? wr*c2*c2 : 0.0);

        std::array<std::vector<Node>, 5> buckets;
        const auto& prev = layers[t];
        for (int pi = 0; pi < (int)prev.size(); ++pi) {
            const auto& nd = prev[pi];
            int k_cur = tile_start ? 0 : nd.k_used;
            double cands[3];
            int dk[3];
            int nc = 0;
            cands[nc] = lo; dk[nc++] = 0;
            if (has_half) {
                cands[nc] = hi; dk[nc++] = 0;
                if (k_cur < 4) {
                    cands[nc] = lo + 0.5; dk[nc++] = 1;
                }
            }
            for (int ci = 0; ci < nc; ++ci) {
                double dq = cands[ci] - x;
                double e0 = a0 * nd.e0 + b0 * dq;
                double e1 = a1 * nd.e1 + b1 * dq;
                double e2 = a2 * nd.e2 + b2 * dq;
                double st = m00*e0*e0 + m11*e1*e1 + m22*e2*e2 + 2.0*(m01*e0*e1 + m02*e0*e2 + m12*e1*e2);
                double mx = std::max({std::abs(e0), std::abs(e1), std::abs(e2)});
                double pen = (mx > 1.15) ? 50.0 * (mx - 1.15) * (mx - 1.15) : 0.0;
                int kn = k_cur + dk[ci];
                buckets[kn].push_back({e0, e1, e2, nd.cum_cost + st + pen, kn, pi, cands[ci]});
            }
        }
        auto& nxt = layers[t + 1];
        int per_k = std::max(1, beam_width / 5);
        for (int k = 0; k < 5; ++k) {
            auto& b = buckets[k];
            if ((int)b.size() > per_k) {
                std::nth_element(b.begin(), b.begin() + per_k, b.end(),
                    [](const Node& u, const Node& v){ return u.cum_cost < v.cum_cost; });
                b.resize(per_k);
            }
            for (auto& nd : b) nxt.push_back(nd);
        }
    }

    const auto& last = layers[N];
    int best_idx = 0;
    for (int i = 1; i < (int)last.size(); ++i) {
        if (last[i].cum_cost < last[best_idx].cum_cost) best_idx = i;
    }
    int cur = best_idx;
    for (int t = N - 1; t >= 0; --t) {
        Q_out[t] = layers[t + 1][cur].q_val;
        cur = layers[t + 1][cur].parent;
    }
}

}

CPP
