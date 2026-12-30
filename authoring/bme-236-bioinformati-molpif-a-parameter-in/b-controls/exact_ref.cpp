#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <limits>

// Exact Hungarian algorithm for min-cost assignment on N x N matrix C (row-major).
// Returns dual potentials u[0..N-1], v[0..N-1] such that u[i] + v[j] <= C[i*N+j]
// and sum(u) + sum(v) == min_A sum_i C[i, A[i]].
static void hungarian_min(int N, const double* C, double* u_out, double* v_out) {
    // 1-indexed standard O(N^3) Hungarian algorithm
    std::vector<double> u(N + 1, 0.0), v(N + 1, 0.0);
    std::vector<int> p(N + 1, 0), way(N + 1, 0);
    for (int i = 1; i <= N; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<double> minv(N + 1, std::numeric_limits<double>::infinity());
        std::vector<char> used(N + 1, 0);
        do {
            used[j0] = 1;
            int i0 = p[j0];
            double delta = std::numeric_limits<double>::infinity();
            int j1 = 0;
            const double* row = C + (i0 - 1) * N;
            for (int j = 1; j <= N; ++j) {
                if (!used[j]) {
                    double cur = row[j - 1] - u[i0] - v[j];
                    if (cur < minv[j]) {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if (minv[j] < delta) {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for (int j = 0; j <= N; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);
        do {
            int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0);
    }
    for (int i = 0; i < N; ++i) u_out[i] = u[i + 1];
    for (int j = 0; j < N; ++j) v_out[j] = v[j + 1];
}

// Compute forward DP F[S] and backward DP G[S] for a given row ordering perm[0..N-1].
// F[S] = sum over bijections of perm[0..|S|-1] -> S
// G[S] = sum over bijections of perm[|S|..N-1] -> complement(S)
static void compute_fg(
    int N,
    const double* W,
    const int* perm,
    const std::vector<std::vector<int>>& masks_by_pop,
    double* F,
    double* G
) {
    const int full = (1 << N) - 1;
    std::memset(F, 0, sizeof(double) * (1 << N));
    std::memset(G, 0, sizeof(double) * (1 << N));
    F[0] = 1.0;
    for (int k = 0; k < N; ++k) {
        const double* wrow = W + perm[k] * N;
        for (int s : masks_by_pop[k]) {
            double fs = F[s];
            if (fs == 0.0) continue;
            int avail = full ^ s;
            while (avail) {
                int bit = avail & -avail;
                int a = __builtin_ctz(bit);
                F[s | bit] += fs * wrow[a];
                avail ^= bit;
            }
        }
    }
    G[full] = 1.0;
    for (int k = N - 1; k >= 0; --k) {
        const double* wrow = W + perm[k] * N;
        for (int s : masks_by_pop[k]) {
            double acc = 0.0;
            int avail = full ^ s;
            while (avail) {
                int bit = avail & -avail;
                int a = __builtin_ctz(bit);
                acc += wrow[a] * G[s | bit];
                avail ^= bit;
            }
            G[s] = acc;
        }
    }
}

extern "C" {

// Exact conditional joint mass[H, N, N], bonds[N, N], and pose log-evidence logZ[H].
// logL: (H, N, N) float64 log-likelihood matrix
// prior: (H,) float64 strictly positive pose prior
// adj: (N, N) int32 symmetric 0/1 adjacency on free atoms (zero diagonal)
// mass_out: (H, N, N) float64
// bonds_out: (N, N) float64
// pose_prob_out: (H,) float64
int exact_posterior(
    int H,
    int N,
    const double* logL,
    const double* prior,
    const int32_t* adj,
    double* mass_out,
    double* bonds_out,
    double* pose_prob_out
) {
    if (N < 2 || N > 14 || H < 1) return -1;
    const int num_masks = 1 << N;
    const int full = num_masks - 1;

    // Group masks by popcount
    std::vector<std::vector<int>> masks_by_pop(N + 1);
    for (int s = 0; s < num_masks; ++s) {
        masks_by_pop[__builtin_popcount(s)].push_back(s);
    }

    // Collect undirected edges (a < b) of free-atom graph
    std::vector<std::pair<int, int>> edges;
    for (int a = 0; a < N; ++a) {
        for (int b = a + 1; b < N; ++b) {
            if (adj[a * N + b]) edges.emplace_back(a, b);
        }
    }

    // Walecki decomposition: M = N (even) or N+1 (odd), m = M/2 Hamiltonian paths
    int M = (N % 2 == 0) ? N : (N + 1);
    int num_paths = M / 2;
    std::vector<std::vector<int>> paths(num_paths);
    for (int r = 0; r < num_paths; ++r) {
        paths[r].reserve(N);
        auto add_v = [&](int v) {
            if (v < N) paths[r].push_back(v);
        };
        add_v(r);
        for (int step = 1; step < M; ++step) {
            int v;
            if (step % 2 == 1) {
                v = (r + (step + 1) / 2) % M;
            } else {
                v = (r - step / 2 + M) % M;
            }
            add_v(v);
        }
    }

    std::vector<double> C(N * N);
    std::vector<double> u(N), v(N);
    std::vector<double> W(H * N * N);
    std::vector<double> logZ(H);
    std::vector<double> F(num_masks), G(num_masks);
    std::vector<double> pose_mass(H * N * N, 0.0);
    std::vector<double> pose_bonds(H * N * N, 0.0);

    for (int h = 0; h < H; ++h) {
        const double* Lh = logL + h * N * N;
        for (int idx = 0; idx < N * N; ++idx) C[idx] = -Lh[idx];
        hungarian_min(N, C.data(), u.data(), v.data());

        // u[i] + v[a] <= -Lh[i,a] => Lh[i,a] + u[i] + v[a] <= 0
        double shift = 0.0;
        for (int i = 0; i < N; ++i) shift += (-u[i]) + (-v[i]);
        double* Wh = W.data() + h * N * N;
        for (int i = 0; i < N; ++i) {
            for (int a = 0; a < N; ++a) {
                double val = Lh[i * N + a] + u[i] + v[a];
                if (val > 0.0) val = 0.0; // guard tiny FP rounding
                Wh[i * N + a] = std::exp(val);
            }
        }

        // Track which pairs (i, j) have already been accumulated across Walecki paths
        std::vector<char> pair_done(N * N, 0);
        double Z_h = 0.0;

        for (int p = 0; p < num_paths; ++p) {
            const int* perm = paths[p].data();
            compute_fg(N, Wh, perm, masks_by_pop, F.data(), G.data());
            if (p == 0) {
                Z_h = F[full];
                logZ[h] = std::log(prior[h]) + shift + std::log(Z_h);
                double invZ = 1.0 / Z_h;
                double* mh = pose_mass.data() + h * N * N;
                for (int k = 0; k < N; ++k) {
                    int row = perm[k];
                    const double* wrow = Wh + row * N;
                    double* mrow = mh + row * N;
                    for (int s : masks_by_pop[k]) {
                        double fs = F[s];
                        if (fs == 0.0) continue;
                        int avail = full ^ s;
                        while (avail) {
                            int bit = avail & -avail;
                            int a = __builtin_ctz(bit);
                            mrow[a] += fs * wrow[a] * G[s | bit];
                            avail ^= bit;
                        }
                    }
                    for (int a = 0; a < N; ++a) mrow[a] *= invZ;
                }
            }
            if (!edges.empty()) {
                double invZ = 1.0 / Z_h;
                double* bh = pose_bonds.data() + h * N * N;
                for (int k = 0; k < N - 1; ++k) {
                    int r1 = perm[k];
                    int r2 = perm[k + 1];
                    int i_min = std::min(r1, r2);
                    int i_max = std::max(r1, r2);
                    if (pair_done[i_min * N + i_max]) continue;
                    pair_done[i_min * N + i_max] = 1;

                    const double* w1 = Wh + r1 * N;
                    const double* w2 = Wh + r2 * N;
                    double acc = 0.0;
                    for (int s : masks_by_pop[k]) {
                        double fs = F[s];
                        if (fs == 0.0) continue;
                        for (const auto& e : edges) {
                            int a = e.first, b = e.second;
                            int ab_mask = (1 << a) | (1 << b);
                            if (s & ab_mask) continue;
                            double gval = G[s | ab_mask];
                            if (gval == 0.0) continue;
                            acc += fs * gval * (w1[a] * w2[b] + w1[b] * w2[a]);
                        }
                    }
                    double prob = acc * invZ;
                    bh[r1 * N + r2] = prob;
                    bh[r2 * N + r1] = prob;
                }
            }
        }
    }

    // Combine across poses
    double max_logZ = logZ[0];
    for (int h = 1; h < H; ++h) if (logZ[h] > max_logZ) max_logZ = logZ[h];
    double sum_exp = 0.0;
    for (int h = 0; h < H; ++h) {
        pose_prob_out[h] = std::exp(logZ[h] - max_logZ);
        sum_exp += pose_prob_out[h];
    }
    for (int h = 0; h < H; ++h) pose_prob_out[h] /= sum_exp;

    std::memset(mass_out, 0, sizeof(double) * H * N * N);
    std::memset(bonds_out, 0, sizeof(double) * N * N);
    for (int h = 0; h < H; ++h) {
        double ph = pose_prob_out[h];
        const double* mh = pose_mass.data() + h * N * N;
        double* mout = mass_out + h * N * N;
        for (int idx = 0; idx < N * N; ++idx) mout[idx] = ph * mh[idx];
        const double* bh = pose_bonds.data() + h * N * N;
        for (int idx = 0; idx < N * N; ++idx) bonds_out[idx] += ph * bh[idx];
    }
    return 0;
}

} // extern "C"
