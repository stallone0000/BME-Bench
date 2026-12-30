#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr double NEG_INF = -std::numeric_limits<double>::infinity();
constexpr int MAX_N = 14;

inline double log_add_exp(double a, double b) {
    if (a == NEG_INF) return b;
    if (b == NEG_INF) return a;
    if (a < b) std::swap(a, b);
    return a + std::log1p(std::exp(b - a));
}

inline int drop_bit(int mask, int u) {
    int low = mask & ((1 << u) - 1);
    int high = (mask >> (u + 1)) << u;
    return low | high;
}

}  // namespace

extern "C" {

// Exact forward-backward bitmask DP + exact posterior Markov-chain bond marginals.
// Inputs:
//   H, N: 1 <= H <= 5, 2 <= N <= 14
//   log_prior: [H]
//   U: [H * N * N] unary log-potentials U[h, i, a]
//   W: [H * (N-1) * N * N] pairwise log-potentials W[h, i, a, b] (-inf if outside support)
//   graph_free: [N * N] symmetric binary uint8 covalent adjacency on free atoms 0..N-1 (zero diagonal)
// Outputs:
//   out_mass: [H * N * N] exact posterior P(h, A[i] = a)
//   out_bonds: [N * N] exact posterior P(graph[A[i], A[j]] = 1)
//   out_logZ: [1] total log partition function (omitting 1/N! constant)
// Returns 0 on success, -1 if no supported joint outcome exists, -2 on invalid dims.
int exact_posterior_dp(
    int H,
    int N,
    const double* log_prior,
    const double* U,
    const double* W,
    const uint8_t* graph_free,
    double* out_mass,
    double* out_bonds,
    double* out_logZ
) {
    if (N < 2 || N > MAX_N || H < 1) return -2;
    const int num_masks = 1 << N;
    const int full_mask = num_masks - 1;
    const size_t state_count = static_cast<size_t>(num_masks) * N;

    std::vector<std::vector<int>> masks_by_k(N + 1);
    for (int m = 1; m < num_masks; ++m) {
        masks_by_k[__builtin_popcount(m)].push_back(m);
    }

    // Greedy vertex cover of free-atom covalent graph to minimize bond DP passes
    std::vector<std::vector<int>> adj(N);
    for (int u = 0; u < N; ++u) {
        for (int v = 0; v < N; ++v) {
            if (u != v && graph_free[u * N + v]) {
                adj[u].push_back(v);
            }
        }
    }
    std::vector<uint8_t> covered(N * N, 0);
    std::vector<int> cover_nodes;
    std::vector<std::vector<int>> owned_neighbors(N);
    while (true) {
        int best_u = -1;
        int best_d = 0;
        for (int u = 0; u < N; ++u) {
            int d = 0;
            for (int v : adj[u]) {
                if (!covered[u * N + v]) ++d;
            }
            if (d > best_d) {
                best_d = d;
                best_u = u;
            }
        }
        if (best_u < 0) break;
        cover_nodes.push_back(best_u);
        for (int v : adj[best_u]) {
            if (!covered[best_u * N + v]) {
                covered[best_u * N + v] = 1;
                covered[v * N + best_u] = 1;
                owned_neighbors[best_u].push_back(v);
            }
        }
    }

    // Single forward pass per trajectory h, caching F_log_all[h]
    std::vector<std::vector<double>> F_log_all(H);
    std::vector<double> logZ_h(H, NEG_INF);
    for (int h = 0; h < H; ++h) {
        F_log_all[h].assign(state_count, NEG_INF);
        double* F_log = F_log_all[h].data();
        const double* Uh = U + static_cast<size_t>(h) * N * N;
        const double* Wh = W + static_cast<size_t>(h) * (N - 1) * N * N;

        for (int a = 0; a < N; ++a) {
            F_log[(1 << a) * N + a] = Uh[a];
        }
        for (int k = 1; k < N; ++k) {
            const double* Wk = Wh + static_cast<size_t>(k - 1) * N * N;
            const double* Uk = Uh + static_cast<size_t>(k) * N;
            for (int mask : masks_by_k[k]) {
                int rem = full_mask ^ mask;
                int m_iter = mask;
                while (m_iter) {
                    int b = __builtin_ctz(m_iter);
                    m_iter &= m_iter - 1;
                    double fb = F_log[mask * N + b];
                    if (fb == NEG_INF) continue;
                    const double* Wkb = Wk + b * N;
                    int r_iter = rem;
                    while (r_iter) {
                        int a = __builtin_ctz(r_iter);
                        r_iter &= r_iter - 1;
                        double w = Wkb[a];
                        if (w == NEG_INF) continue;
                        int nmask = mask | (1 << a);
                        double& dst = F_log[nmask * N + a];
                        dst = log_add_exp(dst, fb + w + Uk[a]);
                    }
                }
            }
        }
        double lz = NEG_INF;
        for (int a = 0; a < N; ++a) {
            lz = log_add_exp(lz, F_log[full_mask * N + a]);
        }
        if (lz != NEG_INF) {
            logZ_h[h] = log_prior[h] + lz;
        }
    }

    double total_logZ = NEG_INF;
    for (int h = 0; h < H; ++h) {
        total_logZ = log_add_exp(total_logZ, logZ_h[h]);
    }
    *out_logZ = total_logZ;
    if (total_logZ == NEG_INF) return -1;

    std::memset(out_mass, 0, sizeof(double) * static_cast<size_t>(H) * N * N);
    std::memset(out_bonds, 0, sizeof(double) * static_cast<size_t>(N) * N);

    std::vector<double> B_log(state_count);
    const int half_masks = 1 << (N - 1);
    std::vector<double> G_buf;
    if (!cover_nodes.empty()) {
        G_buf.resize(static_cast<size_t>(half_masks) * N * N, 0.0);
    }

    for (int h = 0; h < H; ++h) {
        if (logZ_h[h] == NEG_INF) continue;
        double ph = std::exp(logZ_h[h] - total_logZ);
        if (ph < 1e-18) continue;

        const double* F_log = F_log_all[h].data();
        const double* Uh = U + static_cast<size_t>(h) * N * N;
        const double* Wh = W + static_cast<size_t>(h) * (N - 1) * N * N;

        std::fill(B_log.begin(), B_log.end(), NEG_INF);
        for (int a = 0; a < N; ++a) {
            if (F_log[full_mask * N + a] != NEG_INF) {
                B_log[full_mask * N + a] = 0.0;
            }
        }
        for (int k = N - 1; k >= 1; --k) {
            const double* Wk = Wh + static_cast<size_t>(k - 1) * N * N;
            const double* Uk = Uh + static_cast<size_t>(k) * N;
            for (int mask : masks_by_k[k]) {
                int rem = full_mask ^ mask;
                int m_iter = mask;
                while (m_iter) {
                    int b = __builtin_ctz(m_iter);
                    m_iter &= m_iter - 1;
                    if (F_log[mask * N + b] == NEG_INF) continue;
                    const double* Wkb = Wk + b * N;
                    double val = NEG_INF;
                    int r_iter = rem;
                    while (r_iter) {
                        int a = __builtin_ctz(r_iter);
                        r_iter &= r_iter - 1;
                        double w = Wkb[a];
                        if (w == NEG_INF) continue;
                        double nb = B_log[(mask | (1 << a)) * N + a];
                        if (nb == NEG_INF) continue;
                        val = log_add_exp(val, w + Uk[a] + nb);
                    }
                    B_log[mask * N + b] = val;
                }
            }
        }

        double lz_h = logZ_h[h] - log_prior[h];

        // Exact mass[h, i, a]
        for (int k = 1; k <= N; ++k) {
            int i = k - 1;
            for (int mask : masks_by_k[k]) {
                int m_iter = mask;
                while (m_iter) {
                    int a = __builtin_ctz(m_iter);
                    m_iter &= m_iter - 1;
                    double fl = F_log[mask * N + a];
                    double bl = B_log[mask * N + a];
                    if (fl == NEG_INF || bl == NEG_INF) continue;
                    out_mass[(static_cast<size_t>(h) * N + i) * N + a] +=
                        ph * std::exp(fl + bl - lz_h);
                }
            }
        }

        if (cover_nodes.empty()) continue;

        // Exact posterior Markov-chain propagation for bonds[i, j]
        for (int u : cover_nodes) {
            uint16_t own_bits = 0;
            for (int v : owned_neighbors[u]) own_bits |= static_cast<uint16_t>(1 << v);
            const int u_bit = 1 << u;

            // Case 1: i < j, A[i] = u, A[j] in owned_neighbors[u]
            std::fill(G_buf.begin(), G_buf.end(), 0.0);
            for (int k = N; k >= 1; --k) {
                int step = k - 1;
                const double* Wk = (k < N) ? (Wh + static_cast<size_t>(k - 1) * N * N) : nullptr;
                const double* Uk = (k < N) ? (Uh + static_cast<size_t>(k) * N) : nullptr;
                for (int mask : masks_by_k[k]) {
                    if (!(mask & u_bit)) continue;
                    int midx = drop_bit(mask, u);
                    int rem = full_mask ^ mask;
                    int m_iter = mask;
                    while (m_iter) {
                        int b = __builtin_ctz(m_iter);
                        m_iter &= m_iter - 1;
                        double fb = F_log[mask * N + b];
                        double bb = B_log[mask * N + b];
                        if (fb == NEG_INF || bb == NEG_INF) continue;

                        double* dst = G_buf.data() + (static_cast<size_t>(midx) * N + b) * N;
                        if (own_bits & (1 << b)) {
                            dst[step] = 1.0;
                        }
                        if (k < N) {
                            const double* Wkb = Wk + b * N;
                            int r_iter = rem;
                            while (r_iter) {
                                int a = __builtin_ctz(r_iter);
                                r_iter &= r_iter - 1;
                                double w = Wkb[a];
                                if (w == NEG_INF) continue;
                                int nmask = mask | (1 << a);
                                double ba = B_log[nmask * N + a];
                                if (ba == NEG_INF) continue;
                                double trans = std::exp(w + Uk[a] + ba - bb);
                                int nmidx = drop_bit(nmask, u);
                                const double* src = G_buf.data() + (static_cast<size_t>(nmidx) * N + a) * N;
                                for (int j = step + 1; j < N; ++j) {
                                    dst[j] += trans * src[j];
                                }
                            }
                        }
                        if (b == u && k < N) {
                            double pi = ph * std::exp(fb + bb - lz_h);
                            for (int j = step + 1; j < N; ++j) {
                                double val = pi * dst[j];
                                out_bonds[step * N + j] += val;
                                out_bonds[j * N + step] += val;
                            }
                        }
                    }
                }
            }

            // Case 2: i < j, A[i] in owned_neighbors[u], A[j] = u
            std::fill(G_buf.begin(), G_buf.end(), 0.0);
            for (int k = N - 1; k >= 1; --k) {
                int step = k - 1;
                const double* Wk = Wh + static_cast<size_t>(k - 1) * N * N;
                const double* Uk = Uh + static_cast<size_t>(k) * N;
                for (int mask : masks_by_k[k]) {
                    if (mask & u_bit) continue;
                    int midx = drop_bit(mask, u);
                    int rem = full_mask ^ mask;
                    int m_iter = mask;
                    while (m_iter) {
                        int b = __builtin_ctz(m_iter);
                        m_iter &= m_iter - 1;
                        double fb = F_log[mask * N + b];
                        double bb = B_log[mask * N + b];
                        if (fb == NEG_INF || bb == NEG_INF) continue;

                        double* dst = G_buf.data() + (static_cast<size_t>(midx) * N + b) * N;
                        const double* Wkb = Wk + b * N;
                        int r_iter = rem;
                        while (r_iter) {
                            int a = __builtin_ctz(r_iter);
                            r_iter &= r_iter - 1;
                            double w = Wkb[a];
                            if (w == NEG_INF) continue;
                            int nmask = mask | (1 << a);
                            double ba = B_log[nmask * N + a];
                            if (ba == NEG_INF) continue;
                            double trans = std::exp(w + Uk[a] + ba - bb);
                            if (a == u) {
                                dst[step + 1] += trans;
                            } else if (k + 1 < N) {
                                int nmidx = drop_bit(nmask, u);
                                const double* src = G_buf.data() + (static_cast<size_t>(nmidx) * N + a) * N;
                                for (int j = step + 2; j < N; ++j) {
                                    dst[j] += trans * src[j];
                                }
                            }
                        }
                        if (own_bits & (1 << b)) {
                            double pi = ph * std::exp(fb + bb - lz_h);
                            for (int j = step + 1; j < N; ++j) {
                                double val = pi * dst[j];
                                out_bonds[step * N + j] += val;
                                out_bonds[j * N + step] += val;
                            }
                        }
                    }
                }
            }
        }
    }

    return 0;
}

}  // extern "C"
