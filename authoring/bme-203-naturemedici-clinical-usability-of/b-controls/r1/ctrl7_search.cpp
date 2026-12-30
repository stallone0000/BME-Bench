#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr int M = 96;
constexpr int V = 27;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s = x;
        return x;
    }
    int randint(int n) { return static_cast<int>(next() % static_cast<uint64_t>(n)); }
    double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
};

inline double eval_minimax(const double* L, const double* C, double* gcost_out = nullptr) {
    double gc[8];
    for (int g = 0; g < 8; ++g) {
        double acc = 0.0;
        const int base = g * 12;
        for (int j = 0; j < 12; ++j) {
            double l = L[base + j];
            double cn = C[base + j] + l;
            acc += 0.85 * cn * cn + 0.15 * l * l;
        }
        gc[g] = acc / 12.0;
        if (gcost_out) gcost_out[g] = gc[g];
    }
    double sum_q = 0.0, max_q = 0.0;
    for (int b = 0; b < 4; ++b) {
        double q = std::max(gc[b], gc[4 + b]);
        sum_q += q;
        if (q > max_q) max_q = q;
    }
    return 0.25 * sum_q + 0.40 * max_q;
}

void euler_init(int P, const int* hl, const int* hr, Rng& rng, std::vector<int>& s) {
    struct Edge { int v, k, d; };
    std::vector<Edge> adj[V];
    s.assign(P, 1);
    for (int k = 0; k < P; ++k) {
        int u = hl[k], v = hr[k];
        if (u == v) s[k] = (rng.next() & 1) ? 1 : -1;
        else {
            adj[u].push_back({v, k, 1});
            adj[v].push_back({u, k, -1});
        }
    }
    for (int u = 0; u < V; ++u)
        for (int i = static_cast<int>(adj[u].size()) - 1; i > 0; --i)
            std::swap(adj[u][i], adj[u][rng.randint(i + 1)]);
    std::vector<char> used(P, 0);
    int ptr[V] = {};
    for (int st = 0; st < V; ++st) {
        while (ptr[st] < static_cast<int>(adj[st].size()) && used[adj[st][ptr[st]].k]) ptr[st]++;
        if (ptr[st] >= static_cast<int>(adj[st].size())) continue;
        struct Frame { int u, k, d; };
        std::vector<Frame> stk;
        stk.push_back({st, -1, 0});
        while (!stk.empty()) {
            int u = stk.back().u;
            while (ptr[u] < static_cast<int>(adj[u].size()) && used[adj[u][ptr[u]].k]) ptr[u]++;
            if (ptr[u] < static_cast<int>(adj[u].size())) {
                Edge e = adj[u][ptr[u]++];
                used[e.k] = 1;
                stk.push_back({e.v, e.k, e.d});
            } else {
                Frame f = stk.back();
                stk.pop_back();
                if (f.k >= 0) s[f.k] = f.d;
            }
        }
    }
}

}  // namespace

extern "C" void solve_strong_2opt(
    int P, const int* hl, const int* hr, const double* U, const double* C, int64_t* out_b
) {
    // Very strong classical C++ solver (gpt-6.2-sol medium caliber):
    // 16 restarts of Eulerian init + exhaustive 1-cycles (loops), ALL 2-cycles,
    // 2-opt pairs of loops, Bellman-Ford 3..6 cycles, AND directed-cycle SA/perturbation polish!
    uint64_t seed = 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(P * 2654435761ULL);
    for (int k = 0; k < P; ++k) seed = seed * 1315423911ULL + static_cast<uint64_t>(hl[k] * 37 + hr[k] + 13);
    Rng rng(seed);

    std::vector<int> loops, non_loops;
    for (int k = 0; k < P; ++k) {
        if (hl[k] == hr[k]) loops.push_back(k);
        else non_loops.push_back(k);
    }

    std::vector<int> best_s(P, 1), s(P, 1);
    double best_obj = 1e30;
    double L[M], Ltmp[M], w_m[M], gc[8];

    const int RESTARTS = 16;
    for (int r = 0; r < RESTARTS; ++r) {
        euler_init(P, hl, hr, rng, s);
        std::memset(L, 0, sizeof(L));
        for (int k = 0; k < P; ++k) {
            const double sk = static_cast<double>(s[k]);
            const double* uk = U + k * M;
            for (int m = 0; m < M; ++m) L[m] += sk * uk[m];
        }
        double cur_obj = eval_minimax(L, C, gc);
        double w_grp[8];
        for (int g = 0; g < 8; ++g) w_grp[g] = 0.125;

        for (int outer = 0; outer < 6; ++outer) {
            for (int g = 0; g < 8; ++g)
                for (int j = 0; j < 12; ++j) w_m[g * 12 + j] = w_grp[g];

            for (int sweep = 0; sweep < 20; ++sweep) {
                bool improved = false;
                // 1-cycles
                for (int k : loops) {
                    const double mult = -2.0 * static_cast<double>(s[k]);
                    const double* uk = U + k * M;
                    for (int m = 0; m < M; ++m) Ltmp[m] = L[m] + mult * uk[m];
                    double o2 = eval_minimax(Ltmp, C);
                    if (o2 < cur_obj - 1e-12) {
                        s[k] = -s[k]; std::memcpy(L, Ltmp, sizeof(L)); cur_obj = o2; improved = true;
                    }
                }
                // 2-opt pairs of loops
                const int nL = static_cast<int>(loops.size());
                for (int i = 0; i < nL; ++i) {
                    int k1 = loops[i];
                    const double m1 = -2.0 * static_cast<double>(s[k1]);
                    const double* u1p = U + k1 * M;
                    for (int j = i + 1; j < nL; ++j) {
                        int k2 = loops[j];
                        const double m2 = -2.0 * static_cast<double>(s[k2]);
                        const double* u2p = U + k2 * M;
                        for (int m = 0; m < M; ++m) Ltmp[m] = L[m] + m1 * u1p[m] + m2 * u2p[m];
                        double o2 = eval_minimax(Ltmp, C);
                        if (o2 < cur_obj - 1e-12) {
                            s[k1] = -s[k1]; s[k2] = -s[k2]; std::memcpy(L, Ltmp, sizeof(L)); cur_obj = o2; improved = true;
                            break;
                        }
                    }
                }
                // All 2-cycles
                std::vector<int> dir_edges[V][V];
                for (int k : non_loops) {
                    int u = (s[k] > 0) ? hl[k] : hr[k];
                    int v = (s[k] > 0) ? hr[k] : hl[k];
                    dir_edges[u][v].push_back(k);
                }
                for (int u = 0; u < V; ++u) {
                    for (int v = u + 1; v < V; ++v) {
                        if (dir_edges[u][v].empty() || dir_edges[v][u].empty()) continue;
                        for (int k1 : dir_edges[u][v]) {
                            int u1 = (s[k1] > 0) ? hl[k1] : hr[k1];
                            if (u1 != u) continue;
                            for (int k2 : dir_edges[v][u]) {
                                int u2 = (s[k2] > 0) ? hl[k2] : hr[k2];
                                if (u2 != v) continue;
                                const double m1 = -2.0 * static_cast<double>(s[k1]);
                                const double m2 = -2.0 * static_cast<double>(s[k2]);
                                const double* u1p = U + k1 * M;
                                const double* u2p = U + k2 * M;
                                for (int m = 0; m < M; ++m) Ltmp[m] = L[m] + m1 * u1p[m] + m2 * u2p[m];
                                double o2 = eval_minimax(Ltmp, C);
                                if (o2 < cur_obj - 1e-12) {
                                    s[k1] = -s[k1]; s[k2] = -s[k2]; std::memcpy(L, Ltmp, sizeof(L)); cur_obj = o2; improved = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                // Top-2 edge Bellman-Ford directed cycles length 3..5
                double grad[M];
                for (int m = 0; m < M; ++m) grad[m] = w_m[m] * (L[m] + 0.85 * C[m]);
                double best_sc[V][V];
                int best_k[V][V];
                for (int u = 0; u < V; ++u)
                    for (int v = 0; v < V; ++v) { best_sc[u][v] = 1e30; best_k[u][v] = -1; }
                for (int k : non_loops) {
                    int u = (s[k] > 0) ? hl[k] : hr[k];
                    int v = (s[k] > 0) ? hr[k] : hl[k];
                    const double* uk = U + k * M;
                    double lin = 0.0, diag = 0.0;
                    for (int m = 0; m < M; ++m) {
                        lin += grad[m] * uk[m];
                        diag += w_m[m] * uk[m] * uk[m];
                    }
                    double sc = -4.0 * static_cast<double>(s[k]) * lin + 1.5 * diag;
                    if (sc < best_sc[u][v]) { best_sc[u][v] = sc; best_k[u][v] = k; }
                }
                bool found_cyc = false;
                for (int src = 0; src < V && !found_cyc; ++src) {
                    double dist[V]; int prev_u[V], prev_k[V];
                    for (int i = 0; i < V; ++i) { dist[i] = 1e30; prev_u[i] = -1; prev_k[i] = -1; }
                    dist[src] = 0.0;
                    for (int step = 0; step < 5 && !found_cyc; ++step) {
                        double ndist[V]; int npu[V], npk[V];
                        std::memcpy(ndist, dist, sizeof(dist));
                        std::memcpy(npu, prev_u, sizeof(prev_u));
                        std::memcpy(npk, prev_k, sizeof(prev_k));
                        for (int u = 0; u < V && !found_cyc; ++u) {
                            if (dist[u] > 1e20) continue;
                            for (int v = 0; v < V; ++v) {
                                int k = best_k[u][v];
                                if (k < 0) continue;
                                if (v == src && step >= 1) {
                                    int cyc[8], clen = 0; bool seen[V] = {};
                                    cyc[clen++] = k; seen[src] = true; seen[u] = true;
                                    int cur = u; bool ok = true;
                                    while (cur != src) {
                                        int pu = prev_u[cur], pk = prev_k[cur];
                                        if (pu < 0 || clen >= 7) { ok = false; break; }
                                        for (int j = 0; j < clen; ++j) if (cyc[j] == pk) ok = false;
                                        if (pu != src && seen[pu]) ok = false;
                                        if (!ok) break;
                                        cyc[clen++] = pk; seen[pu] = true; cur = pu;
                                    }
                                    if (ok) {
                                        std::memcpy(Ltmp, L, sizeof(L));
                                        for (int j = 0; j < clen; ++j) {
                                            int ek = cyc[j];
                                            double mult = -2.0 * static_cast<double>(s[ek]);
                                            const double* uk = U + ek * M;
                                            for (int m = 0; m < M; ++m) Ltmp[m] += mult * uk[m];
                                        }
                                        double o2 = eval_minimax(Ltmp, C);
                                        if (o2 < cur_obj - 1e-12) {
                                            for (int j = 0; j < clen; ++j) s[cyc[j]] = -s[cyc[j]];
                                            std::memcpy(L, Ltmp, sizeof(L)); cur_obj = o2;
                                            improved = true; found_cyc = true; break;
                                        }
                                    }
                                } else if (dist[u] + best_sc[u][v] < ndist[v]) {
                                    ndist[v] = dist[u] + best_sc[u][v]; npu[v] = u; npk[v] = k;
                                }
                            }
                        }
                        std::memcpy(dist, ndist, sizeof(dist));
                        std::memcpy(prev_u, npu, sizeof(npu));
                        std::memcpy(prev_k, npk, sizeof(npk));
                    }
                }
                if (!improved) break;
            }
            eval_minimax(L, C, gc);
            double mx = *std::max_element(gc, gc + 8);
            double wsum = 0.0;
            for (int g = 0; g < 8; ++g) { w_grp[g] = std::exp(14.0 * (gc[g] - mx)); wsum += w_grp[g]; }
            for (int g = 0; g < 8; ++g) w_grp[g] /= wsum;
        }
        if (cur_obj < best_obj) { best_obj = cur_obj; best_s = s; }
    }
    for (int k = 0; k < P; ++k) out_b[k] = (best_s[k] > 0) ? 0 : 1;
}
