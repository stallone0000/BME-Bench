// Independent exact Pareto-optimal migration history enumerator and batch evaluator.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

struct HistorySummary {
    int m;
    int c;
    int s;
    double g;
    double o;
    std::vector<uint8_t> z;
};

struct TreeData {
    int N;
    int K;
    int W;
    std::vector<int> parent;
    std::vector<double> branch_dist;
    std::vector<std::vector<int>> children;
    std::vector<std::vector<int>> wit_sites;
    std::vector<double> neg_log_G_clone;
    double neg_log_G_wit;
    std::vector<double> neg_log_O;

    std::vector<std::vector<int>> dp_m;
    std::vector<std::vector<int>> best_edge_m;
    std::vector<std::vector<int>> wit_mig_cost;
    int m_single;
    std::vector<uint32_t> anc_mask;
    std::vector<std::vector<int>> sub_wit_cnt;
};

void init_tree(TreeData& T, int N, int K, const int* parent, const double* branch_dist,
               int W, const int* wit_clone, const int* wit_site, const double* O) {
    T.N = N;
    T.K = K;
    T.W = W;
    T.parent.assign(parent, parent + N);
    T.branch_dist.assign(branch_dist, branch_dist + N);
    T.children.assign(N, {});
    T.wit_sites.assign(N, {});
    for (int u = 1; u < N; ++u) {
        T.children[parent[u]].push_back(u);
    }
    for (int w = 0; w < W; ++w) {
        T.wit_sites[wit_clone[w]].push_back(wit_site[w]);
    }
    T.neg_log_G_clone.assign(N, 0.0);
    for (int u = 1; u < N; ++u) {
        T.neg_log_G_clone[u] = -std::log(0.01 + branch_dist[u]);
    }
    T.neg_log_G_wit = -std::log(0.01);
    T.neg_log_O.assign(K, 0.0);
    for (int k = 0; k < K; ++k) {
        T.neg_log_O[k] = -std::log(0.01 + O[k]);
    }

    T.anc_mask.assign(N, 0u);
    for (int u = 1; u < N; ++u) {
        int p = parent[u];
        T.anc_mask[u] = T.anc_mask[p] | (1u << p);
    }

    T.wit_mig_cost.assign(N, std::vector<int>(K, 0));
    for (int u = 0; u < N; ++u) {
        for (int k = 0; k < K; ++k) {
            int cnt = 0;
            for (int ws : T.wit_sites[u]) {
                if (ws != k) ++cnt;
            }
            T.wit_mig_cost[u][k] = cnt;
        }
    }

    T.dp_m.assign(N, std::vector<int>(K, 0));
    T.best_edge_m.assign(N, std::vector<int>(K, 0));
    for (int u = N - 1; u >= 0; --u) {
        for (int k = 0; k < K; ++k) {
            int cost = T.wit_mig_cost[u][k];
            for (int v : T.children[u]) {
                cost += T.best_edge_m[v][k];
            }
            T.dp_m[u][k] = cost;
        }
        if (u > 0) {
            for (int pk = 0; pk < K; ++pk) {
                int best = 1000000000;
                for (int k = 0; k < K; ++k) {
                    int c = T.dp_m[u][k] + (k != pk ? 1 : 0);
                    if (c < best) best = c;
                }
                T.best_edge_m[u][pk] = best;
            }
        }
    }

    T.sub_wit_cnt.assign(N, std::vector<int>(K, 0));
    std::vector<int> sub_wit_tot(N, 0);
    for (int u = N - 1; u >= 0; --u) {
        for (int ws : T.wit_sites[u]) {
            T.sub_wit_cnt[u][ws]++;
            sub_wit_tot[u]++;
        }
        for (int v : T.children[u]) {
            for (int k = 0; k < K; ++k) T.sub_wit_cnt[u][k] += T.sub_wit_cnt[v][k];
            sub_wit_tot[u] += sub_wit_tot[v];
        }
    }
    std::vector<int> dp_single(N, 0);
    for (int u = N - 1; u >= 0; --u) {
        int cost0 = T.wit_mig_cost[u][0];
        for (int v : T.children[u]) cost0 += dp_single[v];
        if (u == 0) {
            dp_single[u] = cost0;
        } else {
            int best = cost0;
            if (sub_wit_tot[u] > 0) {
                for (int k = 1; k < K; ++k) {
                    if (T.sub_wit_cnt[u][k] == sub_wit_tot[u]) {
                        if (1 < best) best = 1;
                    }
                }
            }
            dp_single[u] = best;
        }
    }
    T.m_single = dp_single[0];
}

inline void eval_history(const TreeData& T, const uint8_t* z, int& m_out, int& c_out, int& s_out,
                         int& rec_out, double& g_out, double& o_out) {
    const int N = T.N;
    const int K = T.K;
    int m = 0;
    int prim_m = 0;
    double sum_g = 0.0;
    double sum_o = 0.0;
    uint64_t route_mask = 0;
    uint32_t seed_mask = 0;

    uint32_t clone_mig_by_route[49];
    uint32_t wit_parent_by_route[49];
    std::memset(clone_mig_by_route, 0, sizeof(uint32_t) * (K * K));
    std::memset(wit_parent_by_route, 0, sizeof(uint32_t) * (K * K));

    for (int ws : T.wit_sites[0]) {
        if (ws != 0) {
            ++m;
            ++prim_m;
            sum_g += T.neg_log_G_wit;
            sum_o += T.neg_log_O[ws];
            int r = ws;
            route_mask |= (1ULL << r);
            seed_mask |= 1u;
            wit_parent_by_route[r] |= 1u;
        }
    }
    for (int u = 1; u < N; ++u) {
        int pu = T.parent[u];
        int zu = z[u];
        int zp = z[pu];
        if (zp != zu) {
            ++m;
            sum_g += T.neg_log_G_clone[u];
            if (zp == 0) {
                ++prim_m;
                sum_o += T.neg_log_O[zu];
            }
            int r = zp * K + zu;
            route_mask |= (1ULL << r);
            seed_mask |= (1u << zp);
            clone_mig_by_route[r] |= (1u << u);
        }
        for (int ws : T.wit_sites[u]) {
            if (ws != zu) {
                ++m;
                sum_g += T.neg_log_G_wit;
                if (zu == 0) {
                    ++prim_m;
                    sum_o += T.neg_log_O[ws];
                }
                int r = zu * K + ws;
                route_mask |= (1ULL << r);
                seed_mask |= (1u << zu);
                wit_parent_by_route[r] |= (1u << u);
            }
        }
    }

    int rec = 0;
    uint64_t rm = route_mask;
    while (rm) {
        int r = __builtin_ctzll(rm);
        rm &= rm - 1;
        uint32_t cm = clone_mig_by_route[r];
        if (!cm) continue;
        uint32_t A_r = 0;
        uint32_t tmp = cm;
        while (tmp) {
            int v2 = __builtin_ctz(tmp);
            tmp &= tmp - 1;
            A_r |= T.anc_mask[v2];
        }
        uint32_t wm = wit_parent_by_route[r];
        while (wm) {
            int u2 = __builtin_ctz(wm);
            wm &= wm - 1;
            A_r |= T.anc_mask[u2] | (1u << u2);
        }
        rec += __builtin_popcount(cm & A_r);
    }

    m_out = m;
    rec_out = rec;
    c_out = __builtin_popcountll(route_mask) + rec;
    s_out = __builtin_popcount(seed_mask);
    g_out = (m > 0) ? (sum_g / static_cast<double>(m)) : 0.0;
    o_out = (prim_m > 0) ? (sum_o / static_cast<double>(prim_m)) : 0.0;
}

struct FrontierTriple {
    int m, c, s;
};

struct ExactSolver {
    const TreeData& T;
    std::vector<FrontierTriple> front;
    std::vector<HistorySummary> kept;
    uint8_t z[32];
    int max_kept_limit;
    int max_node_limit;
    int nodes_visited;
    bool overflow;

    bool is_strictly_dominated(int m, int c, int s) const {
        for (const auto& f : front) {
            if (f.m <= m && f.c <= c && f.s <= s && (f.m < m || f.c < c || f.s < s)) {
                return true;
            }
        }
        return false;
    }

    void update_front(int m, int c, int s) {
        if (is_strictly_dominated(m, c, s)) return;
        for (const auto& f : front) {
            if (f.m == m && f.c == c && f.s == s) return;
        }
        std::vector<FrontierTriple> nf;
        nf.reserve(front.size() + 1);
        for (const auto& f : front) {
            if (!(m <= f.m && c <= f.c && s <= f.s && (m < f.m || c < f.c || s < f.s))) {
                nf.push_back(f);
            }
        }
        nf.push_back({m, c, s});
        front.swap(nf);
    }

    void dfs(int idx, int cur_m, int rem_lb, uint64_t route_mask, uint32_t seed_mask,
             uint32_t dest_mask, uint32_t already_rec, uint32_t* clone_mig_by_route) {
        if (overflow) return;
        if (max_node_limit > 0 && ++nodes_visited > max_node_limit) {
            overflow = true;
            return;
        }
        int m_lb = cur_m + rem_lb;
        if (m_lb > T.m_single) return;

        int s_lb = __builtin_popcount(seed_mask | 1u);
        int missing_dests = __builtin_popcount(((1u << T.K) - 2u) & ~dest_mask);
        int c_lb = __builtin_popcountll(route_mask) + missing_dests + __builtin_popcount(already_rec);
        if (c_lb < T.K - 1) c_lb = T.K - 1;

        if (is_strictly_dominated(m_lb, c_lb, s_lb)) return;

        if (idx == T.N) {
            int m, c, s, rec;
            double g, o;
            eval_history(T, z, m, c, s, rec, g, o);
            if (!is_strictly_dominated(m, c, s)) {
                update_front(m, c, s);
                if (max_kept_limit > 0 && static_cast<int>(kept.size()) >= max_kept_limit) {
                    std::vector<HistorySummary> comp;
                    comp.reserve(kept.size());
                    for (auto& h : kept) {
                        if (!is_strictly_dominated(h.m, h.c, h.s)) {
                            comp.push_back(std::move(h));
                        }
                    }
                    kept.swap(comp);
                    if (static_cast<int>(kept.size()) >= max_kept_limit) {
                        overflow = true;
                        return;
                    }
                }
                HistorySummary hs;
                hs.m = m; hs.c = c; hs.s = s; hs.g = g; hs.o = o;
                hs.z.assign(z, z + T.N);
                kept.push_back(std::move(hs));
            }
            return;
        }

        int p = T.parent[idx];
        int zp = z[p];
        int base_rem = rem_lb - T.best_edge_m[idx][zp];
        const int K = T.K;

        int order[7];
        int score[7];
        for (int k = 0; k < K; ++k) {
            order[k] = k;
            score[k] = (k != zp ? 1 : 0) + T.dp_m[idx][k];
        }
        for (int i = 1; i < K; ++i) {
            int ko = order[i], ks = score[i];
            int j = i - 1;
            while (j >= 0 && score[j] > ks) {
                order[j + 1] = order[j];
                score[j + 1] = score[j];
                --j;
            }
            order[j + 1] = ko;
            score[j + 1] = ks;
        }

        uint32_t anc_idx = T.anc_mask[idx];
        uint32_t anc_or_self = anc_idx | (1u << idx);

        for (int oi = 0; oi < K; ++oi) {
            int k = order[oi];
            int edge_m = (k != zp ? 1 : 0);
            int next_m = cur_m + edge_m + T.wit_mig_cost[idx][k];
            int next_rem = base_rem;
            for (int v : T.children[idx]) {
                next_rem += T.best_edge_m[v][k];
            }
            if (next_m + next_rem > T.m_single) continue;

            z[idx] = static_cast<uint8_t>(k);
            uint64_t next_rm = route_mask;
            uint32_t next_sm = seed_mask;
            uint32_t next_dm = dest_mask;
            uint32_t next_rec = already_rec;

            int r_edge = -1;
            if (edge_m) {
                r_edge = zp * K + k;
                next_rm |= (1ULL << r_edge);
                next_sm |= (1u << zp);
                next_dm |= (1u << k);
                next_rec |= (clone_mig_by_route[r_edge] & anc_idx);
                clone_mig_by_route[r_edge] |= (1u << idx);
            }
            for (int ws : T.wit_sites[idx]) {
                if (ws != k) {
                    int rw = k * K + ws;
                    next_rm |= (1ULL << rw);
                    next_sm |= (1u << k);
                    next_dm |= (1u << ws);
                    next_rec |= (clone_mig_by_route[rw] & anc_or_self);
                }
            }

            dfs(idx + 1, next_m, next_rem, next_rm, next_sm, next_dm, next_rec, clone_mig_by_route);

            if (edge_m) {
                clone_mig_by_route[r_edge] &= ~(1u << idx);
            }
            if (overflow) return;
        }
    }

    void run() {
        front.clear();
        kept.clear();
        overflow = false;
        front.push_back({T.m_single, T.K - 1, 1});

        z[0] = 0;
        uint64_t rm = 0;
        uint32_t sm = 0;
        uint32_t dm = 0;
        int cur_m = 0;
        for (int ws : T.wit_sites[0]) {
            if (ws != 0) {
                ++cur_m;
                rm |= (1ULL << ws);
                sm |= 1u;
                dm |= (1u << ws);
            }
        }
        int rem_lb = 0;
        for (int v : T.children[0]) {
            rem_lb += T.best_edge_m[v][0];
        }
        uint32_t clone_mig_by_route[49];
        std::memset(clone_mig_by_route, 0, sizeof(clone_mig_by_route));
        dfs(1, cur_m, rem_lb, rm, sm, dm, 0u, clone_mig_by_route);

        std::vector<HistorySummary> final_kept;
        final_kept.reserve(kept.size());
        for (auto& h : kept) {
            if (!is_strictly_dominated(h.m, h.c, h.s)) {
                final_kept.push_back(std::move(h));
            }
        }
        kept.swap(final_kept);
    }
};

} // namespace

extern "C" {

int enumerate_pareto(
    int N, int K, const int* parent, const double* branch_dist,
    int W, const int* wit_clone, const int* wit_site, const double* O,
    int max_kept_limit, int max_node_limit, int out_cap,
    int* out_mcs, double* out_go, uint8_t* out_z
) {
    TreeData T;
    init_tree(T, N, K, parent, branch_dist, W, wit_clone, wit_site, O);
    ExactSolver S{T, {}, {}, {}, max_kept_limit, max_node_limit, 0, false};
    S.run();
    if (S.overflow) return -1;
    int cnt = static_cast<int>(S.kept.size());
    if (cnt > out_cap) return -2 - cnt;
    for (int i = 0; i < cnt; ++i) {
        const auto& h = S.kept[i];
        out_mcs[3 * i + 0] = h.m;
        out_mcs[3 * i + 1] = h.c;
        out_mcs[3 * i + 2] = h.s;
        out_go[2 * i + 0] = h.g;
        out_go[2 * i + 1] = h.o;
        std::memcpy(out_z + i * N, h.z.data(), N);
    }
    return cnt;
}

void eval_batch_exact(
    int N, int K, const int* parent, const double* branch_dist,
    int W, const int* wit_clone, const int* wit_site, const double* O,
    int B, const uint8_t* z_batch,
    int* out_mcs, int* out_rec, double* out_go
) {
    TreeData T;
    init_tree(T, N, K, parent, branch_dist, W, wit_clone, wit_site, O);
    for (int b = 0; b < B; ++b) {
        const uint8_t* zb = z_batch + b * N;
        int m, c, s, rec;
        double g, o;
        eval_history(T, zb, m, c, s, rec, g, o);
        out_mcs[3 * b + 0] = m;
        out_mcs[3 * b + 1] = c;
        out_mcs[3 * b + 2] = s;
        out_rec[b] = rec;
        out_go[2 * b + 0] = g;
        out_go[2 * b + 1] = o;
    }
}

} // extern "C"
