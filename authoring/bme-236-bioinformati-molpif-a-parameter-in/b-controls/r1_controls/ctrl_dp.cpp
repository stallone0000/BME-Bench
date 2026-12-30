#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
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

// Computes exact mass, bonds, AND draws `n_samples` exact posterior samples
// (plus greedy MAP per h) deterministically using seed!
int dp_and_sample(
    int H, int N,
    const double* log_prior,
    const double* U,
    const double* W,
    const uint8_t* graph_free,
    double* out_mass,
    double* out_bonds,
    int n_samples,
    uint64_t seed,
    int* out_cand_h,      // [max_cands]
    int* out_cand_perm,   // [max_cands * N]
    double* out_cand_lp,  // [max_cands]
    int* out_n_cands
) {
    const int num_masks = 1 << N;
    const int full_mask = num_masks - 1;
    const size_t state_count = static_cast<size_t>(num_masks) * N;

    std::vector<std::vector<int>> masks_by_k(N + 1);
    for (int m = 1; m < num_masks; ++m) masks_by_k[__builtin_popcount(m)].push_back(m);

    std::vector<std::vector<int>> adj(N);
    for (int u = 0; u < N; ++u)
        for (int v = 0; v < N; ++v)
            if (u != v && graph_free[u * N + v]) adj[u].push_back(v);

    std::vector<uint8_t> covered(N * N, 0);
    std::vector<int> cover_nodes;
    std::vector<std::vector<int>> owned_neighbors(N);
    while (true) {
        int best_u = -1, best_d = 0;
        for (int u = 0; u < N; ++u) {
            int d = 0;
            for (int v : adj[u]) if (!covered[u * N + v]) ++d;
            if (d > best_d) { best_d = d; best_u = u; }
        }
        if (best_u < 0) break;
        cover_nodes.push_back(best_u);
        for (int v : adj[best_u]) {
            if (!covered[best_u * N + v]) {
                covered[best_u * N + v] = covered[v * N + best_u] = 1;
                owned_neighbors[best_u].push_back(v);
            }
        }
    }

    std::vector<std::vector<double>> F_all(H), B_all(H);
    std::vector<double> logZ_h(H, NEG_INF);

    for (int h = 0; h < H; ++h) {
        F_all[h].assign(state_count, NEG_INF);
        double* F = F_all[h].data();
        const double* Uh = U + static_cast<size_t>(h) * N * N;
        const double* Wh = W + static_cast<size_t>(h) * (N - 1) * N * N;
        for (int a = 0; a < N; ++a) F[(1 << a) * N + a] = Uh[a];
        for (int k = 1; k < N; ++k) {
            const double* Wk = Wh + static_cast<size_t>(k - 1) * N * N;
            const double* Uk = Uh + static_cast<size_t>(k) * N;
            for (int mask : masks_by_k[k]) {
                int rem = full_mask ^ mask;
                int mi = mask;
                while (mi) {
                    int b = __builtin_ctz(mi); mi &= mi - 1;
                    double fb = F[mask * N + b];
                    if (fb == NEG_INF) continue;
                    const double* Wkb = Wk + b * N;
                    int ri = rem;
                    while (ri) {
                        int a = __builtin_ctz(ri); ri &= ri - 1;
                        double w = Wkb[a];
                        if (w == NEG_INF) continue;
                        double& dst = F[(mask | (1 << a)) * N + a];
                        dst = log_add_exp(dst, fb + w + Uk[a]);
                    }
                }
            }
        }
        double lz = NEG_INF;
        for (int a = 0; a < N; ++a) lz = log_add_exp(lz, F[full_mask * N + a]);
        if (lz != NEG_INF) logZ_h[h] = log_prior[h] + lz;
    }

    double total_logZ = NEG_INF;
    for (int h = 0; h < H; ++h) total_logZ = log_add_exp(total_logZ, logZ_h[h]);
    if (total_logZ == NEG_INF) return -1;

    std::memset(out_mass, 0, sizeof(double) * static_cast<size_t>(H) * N * N);
    std::memset(out_bonds, 0, sizeof(double) * static_cast<size_t>(N) * N);
    std::vector<double> G_buf;
    if (!cover_nodes.empty()) G_buf.resize(static_cast<size_t>(1 << (N - 1)) * N * N, 0.0);

    std::vector<double> ph_vec(H, 0.0);
    for (int h = 0; h < H; ++h) {
        if (logZ_h[h] == NEG_INF) continue;
        double ph = std::exp(logZ_h[h] - total_logZ);
        ph_vec[h] = ph;
        B_all[h].assign(state_count, NEG_INF);
        double* B = B_all[h].data();
        const double* F = F_all[h].data();
        const double* Uh = U + static_cast<size_t>(h) * N * N;
        const double* Wh = W + static_cast<size_t>(h) * (N - 1) * N * N;
        for (int a = 0; a < N; ++a) if (F[full_mask * N + a] != NEG_INF) B[full_mask * N + a] = 0.0;
        for (int k = N - 1; k >= 1; --k) {
            const double* Wk = Wh + static_cast<size_t>(k - 1) * N * N;
            const double* Uk = Uh + static_cast<size_t>(k) * N;
            for (int mask : masks_by_k[k]) {
                int rem = full_mask ^ mask;
                int mi = mask;
                while (mi) {
                    int b = __builtin_ctz(mi); mi &= mi - 1;
                    if (F[mask * N + b] == NEG_INF) continue;
                    const double* Wkb = Wk + b * N;
                    double val = NEG_INF;
                    int ri = rem;
                    while (ri) {
                        int a = __builtin_ctz(ri); ri &= ri - 1;
                        double w = Wkb[a];
                        if (w == NEG_INF) continue;
                        double nb = B[(mask | (1 << a)) * N + a];
                        if (nb == NEG_INF) continue;
                        val = log_add_exp(val, w + Uk[a] + nb);
                    }
                    B[mask * N + b] = val;
                }
            }
        }
        if (ph < 1e-18) continue;
        double lz_h = logZ_h[h] - log_prior[h];
        for (int k = 1; k <= N; ++k) {
            int i = k - 1;
            for (int mask : masks_by_k[k]) {
                int mi = mask;
                while (mi) {
                    int a = __builtin_ctz(mi); mi &= mi - 1;
                    double fl = F[mask * N + a], bl = B[mask * N + a];
                    if (fl == NEG_INF || bl == NEG_INF) continue;
                    out_mass[(static_cast<size_t>(h) * N + i) * N + a] += ph * std::exp(fl + bl - lz_h);
                }
            }
        }
        for (int u : cover_nodes) {
            uint16_t own_bits = 0;
            for (int v : owned_neighbors[u]) own_bits |= static_cast<uint16_t>(1 << v);
            const int u_bit = 1 << u;
            std::fill(G_buf.begin(), G_buf.end(), 0.0);
            for (int k = N; k >= 1; --k) {
                int step = k - 1;
                const double* Wk = (k < N) ? (Wh + static_cast<size_t>(k - 1) * N * N) : nullptr;
                const double* Uk = (k < N) ? (Uh + static_cast<size_t>(k) * N) : nullptr;
                for (int mask : masks_by_k[k]) {
                    if (!(mask & u_bit)) continue;
                    int midx = drop_bit(mask, u);
                    int rem = full_mask ^ mask;
                    int mi = mask;
                    while (mi) {
                        int b = __builtin_ctz(mi); mi &= mi - 1;
                        double fb = F[mask * N + b], bb = B[mask * N + b];
                        if (fb == NEG_INF || bb == NEG_INF) continue;
                        double* dst = G_buf.data() + (static_cast<size_t>(midx) * N + b) * N;
                        if (own_bits & (1 << b)) dst[step] = 1.0;
                        if (k < N) {
                            const double* Wkb = Wk + b * N;
                            int ri = rem;
                            while (ri) {
                                int a = __builtin_ctz(ri); ri &= ri - 1;
                                double w = Wkb[a];
                                if (w == NEG_INF) continue;
                                int nmask = mask | (1 << a);
                                double ba = B[nmask * N + a];
                                if (ba == NEG_INF) continue;
                                double tr = std::exp(w + Uk[a] + ba - bb);
                                const double* src = G_buf.data() + (static_cast<size_t>(drop_bit(nmask, u)) * N + a) * N;
                                for (int j = step + 1; j < N; ++j) dst[j] += tr * src[j];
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
            std::fill(G_buf.begin(), G_buf.end(), 0.0);
            for (int k = N - 1; k >= 1; --k) {
                int step = k - 1;
                const double* Wk = Wh + static_cast<size_t>(k - 1) * N * N;
                const double* Uk = Uh + static_cast<size_t>(k) * N;
                for (int mask : masks_by_k[k]) {
                    if (mask & u_bit) continue;
                    int midx = drop_bit(mask, u);
                    int rem = full_mask ^ mask;
                    int mi = mask;
                    while (mi) {
                        int b = __builtin_ctz(mi); mi &= mi - 1;
                        double fb = F[mask * N + b], bb = B[mask * N + b];
                        if (fb == NEG_INF || bb == NEG_INF) continue;
                        double* dst = G_buf.data() + (static_cast<size_t>(midx) * N + b) * N;
                        const double* Wkb = Wk + b * N;
                        int ri = rem;
                        while (ri) {
                            int a = __builtin_ctz(ri); ri &= ri - 1;
                            double w = Wkb[a];
                            if (w == NEG_INF) continue;
                            int nmask = mask | (1 << a);
                            double ba = B[nmask * N + a];
                            if (ba == NEG_INF) continue;
                            double tr = std::exp(w + Uk[a] + ba - bb);
                            if (a == u) {
                                dst[step + 1] += tr;
                            } else if (k + 1 < N) {
                                const double* src = G_buf.data() + (static_cast<size_t>(drop_bit(nmask, u)) * N + a) * N;
                                for (int j = step + 2; j < N; ++j) dst[j] += tr * src[j];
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

    // Exact posterior Markov-chain sampling + greedy MAP per supported h
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    int written = 0;

    auto emit_perm = [&](int h, const int* perm, double lp) {
        out_cand_h[written] = h;
        std::memcpy(out_cand_perm + written * N, perm, sizeof(int) * N);
        out_cand_lp[written] = lp - total_logZ;
        written++;
    };

    int perm_buf[MAX_N];
    double probs_buf[MAX_N];
    int cand_a[MAX_N];

    // Greedy MAP per supported h
    for (int h = 0; h < H; ++h) {
        if (logZ_h[h] == NEG_INF) continue;
        const double* B = B_all[h].data();
        const double* Uh = U + static_cast<size_t>(h) * N * N;
        const double* Wh = W + static_cast<size_t>(h) * (N - 1) * N * N;
        int best_a = -1; double best_v = NEG_INF;
        for (int a = 0; a < N; ++a) {
            double b = B[(1 << a) * N + a];
            if (b == NEG_INF) continue;
            double v = Uh[a] + b;
            if (v > best_v) { best_v = v; best_a = a; }
        }
        if (best_a < 0) continue;
        perm_buf[0] = best_a;
        int mask = 1 << best_a;
        double lp = log_prior[h] + Uh[best_a];
        int cur = best_a;
        for (int k = 1; k < N; ++k) {
            const double* Wk = Wh + static_cast<size_t>(k - 1) * N * N + cur * N;
            const double* Uk = Uh + static_cast<size_t>(k) * N;
            best_a = -1; best_v = NEG_INF;
            for (int a = 0; a < N; ++a) {
                if (mask & (1 << a)) continue;
                double w = Wk[a];
                if (w == NEG_INF) continue;
                double b = B[(mask | (1 << a)) * N + a];
                if (b == NEG_INF) continue;
                double v = w + Uk[a] + b;
                if (v > best_v) { best_v = v; best_a = a; }
            }
            perm_buf[k] = best_a;
            lp += Wk[best_a] + Uk[best_a];
            mask |= (1 << best_a);
            cur = best_a;
        }
        emit_perm(h, perm_buf, lp);
    }

    // Stochastic exact Markov-chain draws
    for (int s = 0; s < n_samples; ++s) {
        double u = unif(rng), acc = 0.0;
        int h = H - 1;
        for (int hh = 0; hh < H; ++hh) {
            acc += ph_vec[hh];
            if (u <= acc && logZ_h[hh] != NEG_INF) { h = hh; break; }
        }
        if (logZ_h[h] == NEG_INF) {
            for (int hh = 0; hh < H; ++hh) if (logZ_h[hh] != NEG_INF) { h = hh; break; }
        }
        const double* B = B_all[h].data();
        const double* Uh = U + static_cast<size_t>(h) * N * N;
        const double* Wh = W + static_cast<size_t>(h) * (N - 1) * N * N;
        int cnt = 0;
        double mv = NEG_INF;
        for (int a = 0; a < N; ++a) {
            double b = B[(1 << a) * N + a];
            if (b == NEG_INF) continue;
            cand_a[cnt] = a;
            probs_buf[cnt] = Uh[a] + b;
            if (probs_buf[cnt] > mv) mv = probs_buf[cnt];
            cnt++;
        }
        double sum_p = 0.0;
        for (int i = 0; i < cnt; ++i) { probs_buf[i] = std::exp(probs_buf[i] - mv); sum_p += probs_buf[i]; }
        double u0 = unif(rng) * sum_p, a0_acc = 0.0;
        int cur = cand_a[cnt - 1];
        for (int i = 0; i < cnt; ++i) { a0_acc += probs_buf[i]; if (u0 <= a0_acc) { cur = cand_a[i]; break; } }
        perm_buf[0] = cur;
        int mask = 1 << cur;
        double lp = log_prior[h] + Uh[cur];
        for (int k = 1; k < N; ++k) {
            const double* Wk = Wh + static_cast<size_t>(k - 1) * N * N + cur * N;
            const double* Uk = Uh + static_cast<size_t>(k) * N;
            cnt = 0; mv = NEG_INF;
            for (int a = 0; a < N; ++a) {
                if (mask & (1 << a)) continue;
                double w = Wk[a];
                if (w == NEG_INF) continue;
                double b = B[(mask | (1 << a)) * N + a];
                if (b == NEG_INF) continue;
                cand_a[cnt] = a;
                probs_buf[cnt] = w + Uk[a] + b;
                if (probs_buf[cnt] > mv) mv = probs_buf[cnt];
                cnt++;
            }
            sum_p = 0.0;
            for (int i = 0; i < cnt; ++i) { probs_buf[i] = std::exp(probs_buf[i] - mv); sum_p += probs_buf[i]; }
            double uk = unif(rng) * sum_p, ak_acc = 0.0;
            int nxt = cand_a[cnt - 1];
            for (int i = 0; i < cnt; ++i) { ak_acc += probs_buf[i]; if (uk <= ak_acc) { nxt = cand_a[i]; break; } }
            perm_buf[k] = nxt;
            lp += Wk[nxt] + Uk[nxt];
            mask |= (1 << nxt);
            cur = nxt;
        }
        emit_perm(h, perm_buf, lp);
    }

    *out_n_cands = written;
    return 0;
}

}  // extern "C"
