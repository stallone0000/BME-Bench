#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr int LANES = 12;
constexpr int PAIRS = 6;
constexpr int TILE = 32;
constexpr double INV_SQRT2 = 0.70710678118654752440084436210485;
constexpr double Z_DECAY = 0.985;
constexpr double Y_ZCOEF = 0.65;
constexpr double EXC_LIM = 1.56;

inline int get_choices(double x, int8_t nibs[3], uint8_t refs[3], double pvals[3], double qvals[3]) {
    double fl = std::floor(x);
    double ce = std::ceil(x);
    if (x == fl) {
        int8_t iv = static_cast<int8_t>(fl);
        nibs[0] = iv;
        refs[0] = 0;
        pvals[0] = fl;
        qvals[0] = fl;
        return 1;
    }
    int8_t iv = static_cast<int8_t>(fl);
    int8_t ic = static_cast<int8_t>(ce);
    // 0: floor (no ref)
    nibs[0] = iv; refs[0] = 0; pvals[0] = fl; qvals[0] = fl;
    // 1: ceil (no ref)
    nibs[1] = ic; refs[1] = 0; pvals[1] = ce; qvals[1] = ce;
    // 2: floor + 0.5 (refined)
    nibs[2] = iv; refs[2] = 1; pvals[2] = fl; qvals[2] = fl + 0.5;
    return 3;
}

void pack_archive(
    int N,
    const std::vector<int8_t>& nib_all,   // [N * 12]
    const std::vector<uint8_t>& ref_all,  // [N * 12]
    uint8_t* out_bytes
) {
    int n_tiles = (N + TILE - 1) / TILE;
    std::memset(out_bytes, 0, static_cast<size_t>(n_tiles) * LANES * 19);
    for (int tau = 0; tau < n_tiles; ++tau) {
        int t0 = tau * TILE;
        int len = std::min(TILE, N - t0);
        for (int l = 0; l < LANES; ++l) {
            uint8_t* rec = out_bytes + (static_cast<size_t>(tau) * LANES + l) * 19;
            uint32_t word = 0;
            uint32_t k = 0;
            for (int off = 0; off < len; ++off) {
                int idx = (t0 + off) * LANES + l;
                uint8_t nib = static_cast<uint8_t>(nib_all[idx]) & 0x0F;
                if ((off & 1) == 0) {
                    rec[off >> 1] |= nib;
                } else {
                    rec[off >> 1] |= static_cast<uint8_t>(nib << 4);
                }
                if (ref_all[idx]) {
                    word |= (static_cast<uint32_t>(off) << (3 + 5 * k));
                    ++k;
                }
            }
            word |= (k & 0x7u);
            rec[16] = static_cast<uint8_t>(word & 0xFFu);
            rec[17] = static_cast<uint8_t>((word >> 8) & 0xFFu);
            rec[18] = static_cast<uint8_t>((word >> 16) & 0xFFu);
        }
    }
}

inline double max3_abs(const double v[3]) {
    double m = std::fabs(v[0]);
    double m1 = std::fabs(v[1]);
    double m2 = std::fabs(v[2]);
    if (m1 > m) m = m1;
    if (m2 > m) m = m2;
    return m;
}

// Control 3: Decoupled naive per-lane error-feedback quantizer with top-4 fractional refinement
void solve_decoupled_naive(int N, const double* sig, uint8_t* out_bytes) {
    std::vector<int8_t> nib_all(N * LANES, 0);
    std::vector<uint8_t> ref_all(N * LANES, 0);
    int n_tiles = (N + TILE - 1) / TILE;

    for (int l = 0; l < LANES; ++l) {
        double u[3] = {0.0, 0.0, 0.0};
        double v[3] = {0.0, 0.0, 0.0};
        for (int tau = 0; tau < n_tiles; ++tau) {
            int t0 = tau * TILE;
            int len = std::min(TILE, N - t0);
            // Pick up to 4 non-integer offsets closest to half-integer
            std::vector<std::pair<double, int>> cands;
            for (int off = 0; off < len; ++off) {
                int t = t0 + off;
                double x = sig[(t * LANES + l) * 10 + 0];
                double fl = std::floor(x);
                if (x != fl) {
                    double frac = x - fl;
                    cands.push_back({std::fabs(frac - 0.5), off});
                }
            }
            std::sort(cands.begin(), cands.end());
            bool use_ref[TILE] = {false};
            for (int j = 0; j < std::min<int>(4, static_cast<int>(cands.size())); ++j) {
                use_ref[cands[j].second] = true;
            }
            for (int off = 0; off < len; ++off) {
                int t = t0 + off;
                const double* s = sig + (t * LANES + l) * 10;
                double x = s[0];
                const double* A = s + 1;
                const double* B = s + 4;
                int8_t nibs[3]; uint8_t refs[3]; double pv[3], qv[3];
                int nc = get_choices(x, nibs, refs, pv, qv);
                int best = 0;
                double best_cost = 1e30;
                for (int c = 0; c < nc; ++c) {
                    if (refs[c] && !use_ref[off]) continue;
                    double un[3], vn[3];
                    for (int j = 0; j < 3; ++j) {
                        un[j] = A[j] * u[j] + B[j] * (pv[c] - x);
                        vn[j] = A[j] * v[j] + B[j] * (qv[c] - x);
                    }
                    double cost = 0.0;
                    for (int j = 0; j < 3; ++j) {
                        cost += un[j] * un[j] + vn[j] * vn[j];
                    }
                    if (max3_abs(un) > 1.45 || max3_abs(vn) > 1.45) cost += 1e6;
                    if (cost < best_cost) {
                        best_cost = cost;
                        best = c;
                    }
                }
                for (int j = 0; j < 3; ++j) {
                    u[j] = A[j] * u[j] + B[j] * (pv[best] - x);
                    v[j] = A[j] * v[j] + B[j] * (qv[best] - x);
                }
                nib_all[t * LANES + l] = nibs[best];
                ref_all[t * LANES + l] = refs[best];
            }
        }
    }
    pack_archive(N, nib_all, ref_all, out_bytes);
}

// Control 4: Round-0 style independent per-lane beam search (W=128)
// Knows all local objectives (Dp, Dq, Switch, Moved, Handoff) + self-Z proxy, but NO partner lane coupling!
void solve_r0_independent_beam(
    int N,
    const double* sig,
    const uint8_t* is_K,
    const uint8_t* is_M,
    const double* h_w,
    uint8_t* out_bytes
) {
    constexpr int W = 128;
    struct Node {
        double u[3];
        double v[3];
        double z_self;
        double score;
        double cum;
        int parent;
        int8_t nib;
        uint8_t ref;
        uint8_t k_used;
    };

    std::vector<int8_t> nib_all(N * LANES, 0);
    std::vector<uint8_t> ref_all(N * LANES, 0);

    // Precompute Dp/Dq lookahead flags
    std::vector<uint8_t> has_dp(N, 0), has_dq(N, 0);
    for (int t = 27; t < N; t += 16) has_dp[t - 16] = 1;
    for (int t = 35; t < N; t += 16) has_dq[t - 16] = 1;

    for (int l = 0; l < LANES; ++l) {
        std::vector<std::vector<Node>> hist(N);
        std::vector<Node> beam;
        Node init{};
        beam.push_back(init);

        for (int t = 0; t < N; ++t) {
            bool tile_start = (t % TILE) == 0;
            const double* s = sig + (t * LANES + l) * 10;
            double x = s[0];
            const double* A = s + 1;
            const double* B = s + 4;
            const double* C = s + 7;
            const double* C_fut = (t + 16 < N) ? (sig + ((t + 16) * LANES + l) * 10 + 7) : nullptr;
            int8_t nibs[3]; uint8_t refs[3]; double pv[3], qv[3];
            int nc = get_choices(x, nibs, refs, pv, qv);

            std::vector<Node> next;
            next.reserve(beam.size() * nc);
            for (int bi = 0; bi < static_cast<int>(beam.size()); ++bi) {
                const Node& cur = beam[bi];
                uint8_t k0 = tile_start ? 0 : cur.k_used;
                for (int c = 0; c < nc; ++c) {
                    if (refs[c] && k0 >= 4) continue;
                    Node nd{};
                    double mabs = 0.0;
                    for (int j = 0; j < 3; ++j) {
                        nd.u[j] = A[j] * cur.u[j] + B[j] * (pv[c] - x);
                        nd.v[j] = A[j] * cur.v[j] + B[j] * (qv[c] - x);
                        mabs = std::max(mabs, std::max(std::fabs(nd.u[j]), std::fabs(nd.v[j])));
                    }
                    double R = C[0] * nd.v[0] + C[1] * nd.v[1] + C[2] * nd.v[2];
                    nd.z_self = Z_DECAY * cur.z_self + R * INV_SQRT2;
                    mabs = std::max(mabs, std::fabs(nd.z_self));
                    if (mabs > 1.50) continue;

                    double step_cost = 0.0;
                    // Shared proxy
                    step_cost += 1.2 * nd.z_self * nd.z_self;
                    // Switch at K
                    if (is_K[t]) {
                        double sw = 0.0;
                        for (int j = 0; j < 3; ++j) {
                            double d = nd.u[j] - nd.v[j];
                            sw += d * d;
                        }
                        step_cost += 12.0 * sw;
                    }
                    // Preview at t (for t+16 in Dp)
                    if (has_dp[t] && C_fut) {
                        double dp = C_fut[0] * nd.u[0] + C_fut[1] * nd.u[1] + C_fut[2] * nd.u[2];
                        step_cost += 1400.0 * dp * dp;
                    }
                    // Full at t (for t+16 in Dq)
                    if (has_dq[t] && C_fut) {
                        double dq = C_fut[0] * nd.v[0] + C_fut[1] * nd.v[1] + C_fut[2] * nd.v[2];
                        step_cost += 1700.0 * dq * dq;
                    }
                    // Moved at M
                    if (is_M[t]) {
                        double Y = R + Y_ZCOEF * nd.z_self;
                        step_cost += 18.0 * Y * Y;
                    }
                    // Handoff
                    if (h_w[t] > 0.0) {
                        double g = nd.z_self * nd.z_self;
                        for (int j = 0; j < 3; ++j) g += nd.u[j] * nd.u[j] + nd.v[j] * nd.v[j];
                        step_cost += 6.0 * h_w[t] * g;
                    }

                    nd.cum = cur.cum + step_cost;
                    // Heuristic future cost (state norm regularization)
                    double heur = 0.35 * (nd.u[0]*nd.u[0] + nd.u[1]*nd.u[1] + nd.u[2]*nd.u[2]
                                        + nd.v[0]*nd.v[0] + nd.v[1]*nd.v[1] + nd.v[2]*nd.v[2])
                                + 1.5 * nd.z_self * nd.z_self;
                    nd.score = nd.cum + heur;
                    nd.parent = bi;
                    nd.nib = nibs[c];
                    nd.ref = refs[c];
                    nd.k_used = k0 + refs[c];
                    next.push_back(nd);
                }
            }
            if (next.empty()) {
                // Fallback ignoring 1.50 soft guard
                const Node& cur = beam[0];
                uint8_t k0 = tile_start ? 0 : cur.k_used;
                Node nd{};
                for (int j = 0; j < 3; ++j) {
                    nd.u[j] = A[j] * cur.u[j] + B[j] * (pv[0] - x);
                    nd.v[j] = A[j] * cur.v[j] + B[j] * (qv[0] - x);
                }
                double R = C[0] * nd.v[0] + C[1] * nd.v[1] + C[2] * nd.v[2];
                nd.z_self = Z_DECAY * cur.z_self + R * INV_SQRT2;
                nd.cum = cur.cum + 1e4;
                nd.score = nd.cum;
                nd.parent = 0;
                nd.nib = nibs[0];
                nd.ref = 0;
                nd.k_used = k0;
                next.push_back(nd);
            }
            if (static_cast<int>(next.size()) > W) {
                std::nth_element(next.begin(), next.begin() + W, next.end(),
                                 [](const Node& a, const Node& b) { return a.score < b.score; });
                next.resize(W);
            }
            hist[t] = next;
            beam.swap(next);
        }

        int best_idx = 0;
        for (int i = 1; i < static_cast<int>(beam.size()); ++i) {
            if (beam[i].cum < beam[best_idx].cum) best_idx = i;
        }
        int cur_idx = best_idx;
        for (int t = N - 1; t >= 0; --t) {
            const Node& nd = hist[t][cur_idx];
            nib_all[t * LANES + l] = nd.nib;
            ref_all[t * LANES + l] = nd.ref;
            cur_idx = nd.parent;
        }
    }
    pack_archive(N, nib_all, ref_all, out_bytes);
}

// Control 5a: Strong Joint Pair-Coupled 13D Backward Value-to-Go (Lyapunov/Riccati) + Forward Greedy Discrete Quantizer
// Models ALL 6 exact quadratic costs & exact pair coupling Z across (2p, 2p+1) on the full 13D state,
// using finite-horizon backward quadratic value propagation (exact 13x13 backward recursion with Riccati damping),
// then picks the best discrete pair action (c0, c1) in {0..8} at each step!
void solve_strong_coupled_lqr_greedy(
    int N,
    const double* sig,
    const uint8_t* is_K,
    const uint8_t* is_M,
    const double* h_w,
    uint8_t* out_bytes
) {
    // 13D state per pair: [U0(0..2), U1(3..5), V0(6..8), V1(9..11), Z(12)]
    std::vector<int8_t> nib_all(N * LANES, 0);
    std::vector<uint8_t> ref_all(N * LANES, 0);

    std::vector<uint8_t> has_dp(N, 0), has_dq(N, 0);
    for (int t = 27; t < N; t += 16) has_dp[t - 16] = 1;
    for (int t = 35; t < N; t += 16) has_dq[t - 16] = 1;

    // Weights balanced across the 6 metrics inversely proportional to ceilings & sample counts
    const double w_sw = 24.0;
    const double w_pr = 2600.0;
    const double w_fu = 3200.0;
    const double w_sh = 2.8;
    const double w_mv = 24.0;
    const double w_ho = 8.0;
    const double discount = 0.88; // effective closed-loop Riccati horizon discounting

    for (int p = 0; p < PAIRS; ++p) {
        int l0 = 2 * p;
        int l1 = 2 * p + 1;
        // Store 13x13 symmetric value matrices P[t]
        std::vector<std::array<double, 169>> P(N);
        std::array<double, 169> Pnext{};
        Pnext.fill(0.0);

        for (int t = N - 1; t >= 0; --t) {
            std::array<double, 169> Q{};
            Q.fill(0.0);

            // Shared: w_sh * Z^2
            Q[12 * 13 + 12] += w_sh;

            // Switch at K: w_sw * (||U0 - V0||^2 + ||U1 - V1||^2)
            if (is_K[t]) {
                for (int j = 0; j < 3; ++j) {
                    // lane 0: idx j and 6+j
                    Q[j * 13 + j] += w_sw;
                    Q[(6 + j) * 13 + (6 + j)] += w_sw;
                    Q[j * 13 + (6 + j)] -= w_sw;
                    Q[(6 + j) * 13 + j] -= w_sw;
                    // lane 1: idx 3+j and 9+j
                    Q[(3 + j) * 13 + (3 + j)] += w_sw;
                    Q[(9 + j) * 13 + (9 + j)] += w_sw;
                    Q[(3 + j) * 13 + (9 + j)] -= w_sw;
                    Q[(9 + j) * 13 + (3 + j)] -= w_sw;
                }
            }

            // Preview at t (for t+16 in Dp)
            if (has_dp[t] && t + 16 < N) {
                const double* c0 = sig + ((t + 16) * LANES + l0) * 10 + 7;
                const double* c1 = sig + ((t + 16) * LANES + l1) * 10 + 7;
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j) {
                        Q[i * 13 + j] += w_pr * c0[i] * c0[j];
                        Q[(3 + i) * 13 + (3 + j)] += w_pr * c1[i] * c1[j];
                    }
            }

            // Full at t (for t+16 in Dq)
            if (has_dq[t] && t + 16 < N) {
                const double* c0 = sig + ((t + 16) * LANES + l0) * 10 + 7;
                const double* c1 = sig + ((t + 16) * LANES + l1) * 10 + 7;
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j) {
                        Q[(6 + i) * 13 + (6 + j)] += w_fu * c0[i] * c0[j];
                        Q[(9 + i) * 13 + (9 + j)] += w_fu * c1[i] * c1[j];
                    }
            }

            // Moved at M: (C0.V0 + 0.65 Z)^2 + (C1.V1 + 0.65 Z)^2
            if (is_M[t]) {
                const double* c0 = sig + (t * LANES + l0) * 10 + 7;
                const double* c1 = sig + (t * LANES + l1) * 10 + 7;
                double v0[13] = {0.0}, v1[13] = {0.0};
                for (int j = 0; j < 3; ++j) {
                    v0[6 + j] = c0[j];
                    v1[9 + j] = c1[j];
                }
                v0[12] = Y_ZCOEF;
                v1[12] = Y_ZCOEF;
                for (int i = 6; i < 13; ++i)
                    for (int j = 6; j < 13; ++j)
                        Q[i * 13 + j] += w_mv * (v0[i] * v0[j] + v1[i] * v1[j]);
            }

            // Handoff
            if (h_w[t] > 0.0) {
                double wh = w_ho * h_w[t];
                for (int i = 0; i < 13; ++i) Q[i * 13 + i] += wh;
            }

            // Propagate F_{t+1}^T P_{t+1} F_{t+1} with discount
            if (t + 1 < N) {
                const double* s0n = sig + ((t + 1) * LANES + l0) * 10;
                const double* s1n = sig + ((t + 1) * LANES + l1) * 10;
                // F_{t+1} is diagonal on 0..11 with diag d[0..11], and row 12 has:
                // F[12, 6+j] = C0n[j]*A0n[j]/sqrt(2), F[12, 9+j] = C1n[j]*A1n[j]/sqrt(2), F[12, 12] = 0.985
                double d[13];
                for (int j = 0; j < 3; ++j) {
                    d[j] = s0n[1 + j];
                    d[3 + j] = s1n[1 + j];
                    d[6 + j] = s0n[1 + j];
                    d[9 + j] = s1n[1 + j];
                }
                d[12] = Z_DECAY;
                double r12[13] = {0.0};
                for (int j = 0; j < 3; ++j) {
                    r12[6 + j] = s0n[7 + j] * s0n[1 + j] * INV_SQRT2;
                    r12[9 + j] = s1n[7 + j] * s1n[1 + j] * INV_SQRT2;
                }
                r12[12] = Z_DECAY;

                // Compute T = Pnext * F (13x13)
                double T[13][13];
                for (int i = 0; i < 13; ++i) {
                    double p_i12 = Pnext[i * 13 + 12];
                    for (int j = 0; j < 12; ++j) {
                        T[i][j] = Pnext[i * 13 + j] * d[j] + p_i12 * r12[j];
                    }
                    T[i][12] = p_i12 * Z_DECAY;
                }
                // Q += discount * F^T * T
                for (int i = 0; i < 13; ++i) {
                    double di = (i < 12) ? d[i] : 0.0;
                    double ri = r12[i];
                    for (int j = 0; j < 13; ++j) {
                        double val = (i < 12 ? di * T[i][j] : 0.0) + ri * T[12][j];
                        Q[i * 13 + j] += discount * val;
                    }
                }
            }
            P[t] = Q;
            Pnext = Q;
        }

        // Forward greedy discrete pass using P[t]
        double st[13] = {0.0};
        int k0 = 0, k1 = 0;
        for (int t = 0; t < N; ++t) {
            if (t % TILE == 0) { k0 = 0; k1 = 0; }
            const double* s0 = sig + (t * LANES + l0) * 10;
            const double* s1 = sig + (t * LANES + l1) * 10;
            int8_t n0[3], n1[3]; uint8_t r0[3], r1[3]; double p0[3], q0[3], p1[3], q1[3];
            int nc0 = get_choices(s0[0], n0, r0, p0, q0);
            int nc1 = get_choices(s1[0], n1, r1, p1, q1);

            double best_cost = 1e30;
            int bc0 = 0, bc1 = 0;
            double best_ns[13] = {0.0};
            const auto& Pt = P[t];

            for (int c0 = 0; c0 < nc0; ++c0) {
                if (r0[c0] && k0 >= 4) continue;
                for (int c1 = 0; c1 < nc1; ++c1) {
                    if (r1[c1] && k1 >= 4) continue;
                    double ns[13];
                    double mabs = 0.0;
                    for (int j = 0; j < 3; ++j) {
                        ns[j]     = s0[1 + j] * st[j]     + s0[4 + j] * (p0[c0] - s0[0]);
                        ns[3 + j] = s1[1 + j] * st[3 + j] + s1[4 + j] * (p1[c1] - s1[0]);
                        ns[6 + j] = s0[1 + j] * st[6 + j] + s0[4 + j] * (q0[c0] - s0[0]);
                        ns[9 + j] = s1[1 + j] * st[9 + j] + s1[4 + j] * (q1[c1] - s1[0]);
                    }
                    double R0 = s0[7] * ns[6] + s0[8] * ns[7] + s0[9] * ns[8];
                    double R1 = s1[7] * ns[9] + s1[8] * ns[10] + s1[9] * ns[11];
                    ns[12] = Z_DECAY * st[12] + (R0 + R1) * INV_SQRT2;
                    for (int i = 0; i < 13; ++i) mabs = std::max(mabs, std::fabs(ns[i]));

                    double cost = 0.0;
                    for (int i = 0; i < 13; ++i) {
                        double row = 0.0;
                        const double* pr = &Pt[i * 13];
                        for (int j = 0; j < 13; ++j) row += pr[j] * ns[j];
                        cost += ns[i] * row;
                    }
                    if (mabs > 1.50) cost += 1e8 * (mabs - 1.50 + 1.0);
                    if (cost < best_cost) {
                        best_cost = cost;
                        bc0 = c0; bc1 = c1;
                        std::memcpy(best_ns, ns, sizeof(ns));
                    }
                }
            }
            std::memcpy(st, best_ns, sizeof(st));
            k0 += r0[bc0];
            k1 += r1[bc1];
            nib_all[t * LANES + l0] = n0[bc0];
            ref_all[t * LANES + l0] = r0[bc0];
            nib_all[t * LANES + l1] = n1[bc1];
            ref_all[t * LANES + l1] = r1[bc1];
        }
    }
    pack_archive(N, nib_all, ref_all, out_bytes);
}

// Control 5b: Strong Joint Pair-Coupled Beam Search (W=160) with exact stage costs
// + future Dp/Dq lookahead & state regularization (caliber of a clean gpt-6.2-sol medium C++ beam solver)
void solve_strong_coupled_beam(
    int N,
    const double* sig,
    const uint8_t* is_K,
    const uint8_t* is_M,
    const double* h_w,
    int beam_w,
    uint8_t* out_bytes
) {
    struct Node {
        double u0[3], u1[3], v0[3], v1[3];
        double z;
        double cum;
        double score;
        int parent;
        int8_t n0, n1;
        uint8_t r0, r1;
        uint8_t k0, k1;
    };

    std::vector<int8_t> nib_all(N * LANES, 0);
    std::vector<uint8_t> ref_all(N * LANES, 0);

    std::vector<uint8_t> has_dp(N, 0), has_dq(N, 0);
    for (int t = 27; t < N; t += 16) has_dp[t - 16] = 1;
    for (int t = 35; t < N; t += 16) has_dq[t - 16] = 1;

    // Precompute next Dp and next Dq target times within horizon 12 steps for lookahead shaping
    std::vector<int> next_dp(N, -1), next_dq(N, -1);
    int ndp = -1, ndq = -1;
    for (int t = N - 1; t >= 0; --t) {
        if (has_dp[t]) ndp = t;
        if (has_dq[t]) ndq = t;
        next_dp[t] = ndp;
        next_dq[t] = ndq;
    }

    for (int p = 0; p < PAIRS; ++p) {
        int l0 = 2 * p;
        int l1 = 2 * p + 1;
        std::vector<std::vector<Node>> hist(N);
        std::vector<Node> beam;
        Node init{};
        beam.push_back(init);

        for (int t = 0; t < N; ++t) {
            bool tile_start = (t % TILE) == 0;
            const double* s0 = sig + (t * LANES + l0) * 10;
            const double* s1 = sig + (t * LANES + l1) * 10;
            int8_t n0[3], n1[3]; uint8_t r0[3], r1[3]; double p0[3], q0[3], p1[3], q1[3];
            int nc0 = get_choices(s0[0], n0, r0, p0, q0);
            int nc1 = get_choices(s1[0], n1, r1, p1, q1);

            const double* c0_fut = (t + 16 < N) ? (sig + ((t + 16) * LANES + l0) * 10 + 7) : nullptr;
            const double* c1_fut = (t + 16 < N) ? (sig + ((t + 16) * LANES + l1) * 10 + 7) : nullptr;

            // Upcoming Dp / Dq projection directions for gentle lookahead shaping
            int dt_dp = (next_dp[t] >= 0) ? (next_dp[t] - t) : 99;
            int dt_dq = (next_dq[t] >= 0) ? (next_dq[t] - t) : 99;
            const double* c0_up_dp = (dt_dp > 0 && dt_dp <= 6 && next_dp[t] + 16 < N) ? (sig + ((next_dp[t] + 16) * LANES + l0) * 10 + 7) : nullptr;
            const double* c1_up_dp = (dt_dp > 0 && dt_dp <= 6 && next_dp[t] + 16 < N) ? (sig + ((next_dp[t] + 16) * LANES + l1) * 10 + 7) : nullptr;
            const double* c0_up_dq = (dt_dq > 0 && dt_dq <= 6 && next_dq[t] + 16 < N) ? (sig + ((next_dq[t] + 16) * LANES + l0) * 10 + 7) : nullptr;
            const double* c1_up_dq = (dt_dq > 0 && dt_dq <= 6 && next_dq[t] + 16 < N) ? (sig + ((next_dq[t] + 16) * LANES + l1) * 10 + 7) : nullptr;
            double w_up_dp = c0_up_dp ? (80.0 * std::pow(0.65, dt_dp)) : 0.0;
            double w_up_dq = c0_up_dq ? (100.0 * std::pow(0.65, dt_dq)) : 0.0;

            std::vector<Node> next;
            next.reserve(beam.size() * nc0 * nc1);

            for (int bi = 0; bi < static_cast<int>(beam.size()); ++bi) {
                const Node& cur = beam[bi];
                uint8_t k0_base = tile_start ? 0 : cur.k0;
                uint8_t k1_base = tile_start ? 0 : cur.k1;
                for (int c0 = 0; c0 < nc0; ++c0) {
                    if (r0[c0] && k0_base >= 4) continue;
                    double u0[3], v0[3];
                    double m0 = 0.0;
                    for (int j = 0; j < 3; ++j) {
                        u0[j] = s0[1 + j] * cur.u0[j] + s0[4 + j] * (p0[c0] - s0[0]);
                        v0[j] = s0[1 + j] * cur.v0[j] + s0[4 + j] * (q0[c0] - s0[0]);
                        m0 = std::max(m0, std::max(std::fabs(u0[j]), std::fabs(v0[j])));
                    }
                    if (m0 > 1.52) continue;
                    double R0 = s0[7] * v0[0] + s0[8] * v0[1] + s0[9] * v0[2];

                    for (int c1 = 0; c1 < nc1; ++c1) {
                        if (r1[c1] && k1_base >= 4) continue;
                        double u1[3], v1[3];
                        double m1 = m0;
                        for (int j = 0; j < 3; ++j) {
                            u1[j] = s1[1 + j] * cur.u1[j] + s1[4 + j] * (p1[c1] - s1[0]);
                            v1[j] = s1[1 + j] * cur.v1[j] + s1[4 + j] * (q1[c1] - s1[0]);
                            m1 = std::max(m1, std::max(std::fabs(u1[j]), std::fabs(v1[j])));
                        }
                        double R1 = s1[7] * v1[0] + s1[8] * v1[1] + s1[9] * v1[2];
                        double z = Z_DECAY * cur.z + (R0 + R1) * INV_SQRT2;
                        m1 = std::max(m1, std::fabs(z));
                        if (m1 > 1.52) continue;

                        double step = 1.6 * z * z;
                        if (is_K[t]) {
                            double sw = 0.0;
                            for (int j = 0; j < 3; ++j) {
                                double d0 = u0[j] - v0[j];
                                double d1 = u1[j] - v1[j];
                                sw += d0 * d0 + d1 * d1;
                            }
                            step += 18.0 * sw;
                        }
                        if (has_dp[t] && c0_fut) {
                            double e0 = c0_fut[0] * u0[0] + c0_fut[1] * u0[1] + c0_fut[2] * u0[2];
                            double e1 = c1_fut[0] * u1[0] + c1_fut[1] * u1[1] + c1_fut[2] * u1[2];
                            step += 2200.0 * (e0 * e0 + e1 * e1);
                        }
                        if (has_dq[t] && c0_fut) {
                            double e0 = c0_fut[0] * v0[0] + c0_fut[1] * v0[1] + c0_fut[2] * v0[2];
                            double e1 = c1_fut[0] * v1[0] + c1_fut[1] * v1[1] + c1_fut[2] * v1[2];
                            step += 2800.0 * (e0 * e0 + e1 * e1);
                        }
                        if (is_M[t]) {
                            double y0 = R0 + Y_ZCOEF * z;
                            double y1 = R1 + Y_ZCOEF * z;
                            step += 22.0 * (y0 * y0 + y1 * y1);
                        }
                        if (h_w[t] > 0.0) {
                            double g = z * z;
                            for (int j = 0; j < 3; ++j) {
                                g += u0[j]*u0[j] + u1[j]*u1[j] + v0[j]*v0[j] + v1[j]*v1[j];
                            }
                            step += 7.5 * h_w[t] * g;
                        }

                        double cum = cur.cum + step;
                        double heur = 0.0;
                        for (int j = 0; j < 3; ++j) {
                            double du0 = u0[j] - v0[j], du1 = u1[j] - v1[j];
                            heur += 0.45 * (u0[j]*u0[j] + u1[j]*u1[j] + v0[j]*v0[j] + v1[j]*v1[j]);
                            heur += 2.5 * (du0 * du0 + du1 * du1);
                        }
                        heur += 3.0 * z * z;
                        if (c0_up_dp) {
                            double e0 = c0_up_dp[0] * u0[0] + c0_up_dp[1] * u0[1] + c0_up_dp[2] * u0[2];
                            double e1 = c1_up_dp[0] * u1[0] + c1_up_dp[1] * u1[1] + c1_up_dp[2] * u1[2];
                            heur += w_up_dp * (e0 * e0 + e1 * e1);
                        }
                        if (c0_up_dq) {
                            double e0 = c0_up_dq[0] * v0[0] + c0_up_dq[1] * v0[1] + c0_up_dq[2] * v0[2];
                            double e1 = c1_up_dq[0] * v1[0] + c1_up_dq[1] * v1[1] + c1_up_dq[2] * v1[2];
                            heur += w_up_dq * (e0 * e0 + e1 * e1);
                        }

                        Node nd;
                        std::memcpy(nd.u0, u0, sizeof(u0));
                        std::memcpy(nd.u1, u1, sizeof(u1));
                        std::memcpy(nd.v0, v0, sizeof(v0));
                        std::memcpy(nd.v1, v1, sizeof(v1));
                        nd.z = z;
                        nd.cum = cum;
                        nd.score = cum + heur;
                        nd.parent = bi;
                        nd.n0 = n0[c0]; nd.n1 = n1[c1];
                        nd.r0 = r0[c0]; nd.r1 = r1[c1];
                        nd.k0 = k0_base + r0[c0];
                        nd.k1 = k1_base + r1[c1];
                        next.push_back(nd);
                    }
                }
            }

            if (next.empty()) {
                const Node& cur = beam[0];
                Node nd{};
                for (int j = 0; j < 3; ++j) {
                    nd.u0[j] = s0[1 + j] * cur.u0[j] + s0[4 + j] * (p0[0] - s0[0]);
                    nd.v0[j] = s0[1 + j] * cur.v0[j] + s0[4 + j] * (q0[0] - s0[0]);
                    nd.u1[j] = s1[1 + j] * cur.u1[j] + s1[4 + j] * (p1[0] - s1[0]);
                    nd.v1[j] = s1[1 + j] * cur.v1[j] + s1[4 + j] * (q1[0] - s1[0]);
                }
                double R0 = s0[7]*nd.v0[0] + s0[8]*nd.v0[1] + s0[9]*nd.v0[2];
                double R1 = s1[7]*nd.v1[0] + s1[8]*nd.v1[1] + s1[9]*nd.v1[2];
                nd.z = Z_DECAY * cur.z + (R0 + R1) * INV_SQRT2;
                nd.cum = cur.cum + 1e6;
                nd.score = nd.cum;
                nd.parent = 0;
                nd.n0 = n0[0]; nd.n1 = n1[0];
                nd.r0 = 0; nd.r1 = 0;
                nd.k0 = tile_start ? 0 : cur.k0;
                nd.k1 = tile_start ? 0 : cur.k1;
                next.push_back(nd);
            }

            if (static_cast<int>(next.size()) > beam_w) {
                std::nth_element(next.begin(), next.begin() + beam_w, next.end(),
                                 [](const Node& a, const Node& b) { return a.score < b.score; });
                next.resize(beam_w);
            }
            hist[t] = next;
            beam.swap(next);
        }

        int best_idx = 0;
        for (int i = 1; i < static_cast<int>(beam.size()); ++i) {
            if (beam[i].cum < beam[best_idx].cum) best_idx = i;
        }
        int cur_idx = best_idx;
        for (int t = N - 1; t >= 0; --t) {
            const Node& nd = hist[t][cur_idx];
            nib_all[t * LANES + l0] = nd.n0;
            ref_all[t * LANES + l0] = nd.r0;
            nib_all[t * LANES + l1] = nd.n1;
            ref_all[t * LANES + l1] = nd.r1;
            cur_idx = nd.parent;
        }
    }
    pack_archive(N, nib_all, ref_all, out_bytes);
}

} // namespace

extern "C" {

void run_decoupled_naive(int N, const double* sig, uint8_t* out_bytes) {
    solve_decoupled_naive(N, sig, out_bytes);
}

void run_r0_independent_beam(
    int N, const double* sig, const uint8_t* is_K, const uint8_t* is_M, const double* h_w, uint8_t* out_bytes
) {
    solve_r0_independent_beam(N, sig, is_K, is_M, h_w, out_bytes);
}

void run_strong_coupled_lqr_greedy(
    int N, const double* sig, const uint8_t* is_K, const uint8_t* is_M, const double* h_w, uint8_t* out_bytes
) {
    solve_strong_coupled_lqr_greedy(N, sig, is_K, is_M, h_w, out_bytes);
}

void run_strong_coupled_beam(
    int N, const double* sig, const uint8_t* is_K, const uint8_t* is_M, const double* h_w, int beam_w, uint8_t* out_bytes
) {
    solve_strong_coupled_beam(N, sig, is_K, is_M, h_w, beam_w, out_bytes);
}

}
