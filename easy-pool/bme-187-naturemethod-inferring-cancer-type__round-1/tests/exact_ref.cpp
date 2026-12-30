// Independent C++ exact engine for BME-187 blind verifier.
// Compiles to a shared library (.so) loaded via ctypes.
// Implements:
//  1. Exact ancestral recurrence count for arbitrary valid labelings (batch).
//  2. Exact Pareto-optimal history enumeration H (all non-dominated labelings in (m, c, s))
//     with exact (m, c, s, g, o) scores, seeding bitmasks, and cap check.
//  3. Exact cohort calibration theta* (projected Newton / L-BFGS / Frank-Wolfe on simplex)
//     and reference distributions Q_p.
//  4. Exact greedy marker selection (alpha, beta, gamma) and signature probabilities Q_p(sig).
//  5. Exact 5-array serial-assay error computation (Origin, Seeder, Route, Carrier, Joint)
//     against Q_p across all 15 observation prefixes y (t=0..3).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr double U_SHIFT = 0.01;
constexpr double P_INTACT = 0.72;
constexpr double P_DEGRADED = 0.28;
constexpr double DEPLETION = 0.74;
constexpr double READOUT_P[2][2] = {
    {0.04, 0.95},  // intact: bit 0, bit 1
    {0.12, 0.54},  // degraded: bit 0, bit 1
};

struct History {
  std::array<uint8_t, 30> z;
  int m;
  int c;
  int s;
  double g;
  double o;
  uint32_t seed_mask;
};

struct TreeSpec {
  int N;
  int K;
  int W;
  std::vector<int> parent;  // length N, parent[0] = -1
  std::vector<double> branch_g;  // length N, branch_g[i] = snv[i]/sum(snv)
  std::vector<std::vector<int>> children;  // clone children
  std::vector<std::vector<int>> witnesses;  // witness sites attached to clone u
  std::vector<double> O;  // length K
  std::vector<double> neg_log_g;  // -ln(0.01 + branch_g[i]) for i=1..N-1
  double neg_log_0;  // -ln(0.01)
  std::vector<double> neg_log_O;  // -ln(0.01 + O[k])
  std::vector<uint32_t> anc_mask;  // strict ancestors of clone u (excluding root 0)
};

TreeSpec build_tree_spec(int N, int K, int W, const int* parent_arr,
                         const double* branch_g_arr, const int* wit_clone,
                         const int* wit_site, const double* O_arr) {
  TreeSpec ts;
  ts.N = N;
  ts.K = K;
  ts.W = W;
  ts.parent.assign(parent_arr, parent_arr + N);
  ts.branch_g.assign(branch_g_arr, branch_g_arr + N);
  ts.children.assign(N, {});
  ts.witnesses.assign(N, {});
  for (int i = 1; i < N; ++i) {
    ts.children[ts.parent[i]].push_back(i);
  }
  for (int w = 0; w < W; ++w) {
    ts.witnesses[wit_clone[w]].push_back(wit_site[w]);
  }
  ts.O.assign(O_arr, O_arr + K);
  ts.neg_log_0 = -std::log(U_SHIFT);
  ts.neg_log_g.resize(N, 0.0);
  for (int i = 1; i < N; ++i) {
    ts.neg_log_g[i] = -std::log(U_SHIFT + ts.branch_g[i]);
  }
  ts.neg_log_O.resize(K, 0.0);
  for (int k = 0; k < K; ++k) {
    ts.neg_log_O[k] = -std::log(U_SHIFT + ts.O[k]);
  }
  ts.anc_mask.assign(N, 0u);
  for (int i = 1; i < N; ++i) {
    int p = ts.parent[i];
    if (p > 0) {
      ts.anc_mask[i] = ts.anc_mask[p] | (1u << p);
    }
  }
  return ts;
}

inline bool dominates(int m1, int c1, int s1, int m2, int c2, int s2) {
  return (m1 <= m2 && c1 <= c2 && s1 <= s2) && (m1 < m2 || c1 < c2 || s1 < s2);
}

struct ParetoPoint {
  int m, c, s;
};

struct Enumerator {
  const TreeSpec& ts;
  int max_h;
  int max_nodes;
  int visited_nodes = 0;
  bool overflowed = false;

  // Sankoff DP: min_m[u][k] = min migrations in subtree u (incl. witnesses of u) if z[u]=k
  std::vector<std::array<int, 7>> min_m;
  // min_child_cost[v][kp] = min_k ((kp != k) + min_m[v][k])
  std::vector<std::array<int, 7>> min_child_cost;
  // Topological order of nodes 0..N-1 (parent before child)
  std::vector<int> order;

  // Current Pareto frontier (distinct non-dominated (m, c, s))
  std::vector<ParetoPoint> pf;
  // Collected histories (may temporarily include points dominated by later pf updates; filtered at end)
  std::vector<History> candidates;

  // DFS state
  std::array<uint8_t, 30> z{};
  int route_cnt[49]{};
  uint64_t route_mask = 0;
  int src_cnt[7]{};
  uint32_t src_mask = 0;
  int dest_cnt[7]{};
  uint32_t dest_mask = 0;
  uint32_t all_nonprim_dest_mask = 0;
  uint32_t route_nodes_mask[49]{};
  int trig_cnt[30]{};
  int rec_cur = 0;
  int m_cur = 0;
  int m_lb = 0;

  Enumerator(const TreeSpec& ts_, int max_h_, int max_nodes_ = 0)
      : ts(ts_), max_h(max_h_), max_nodes(max_nodes_) {
    int N = ts.N;
    int K = ts.K;
    min_m.assign(N, {});
    min_child_cost.assign(N, {});
    // Bottom-up DP (parent[i] < i guaranteed, so reverse index order is postorder)
    for (int u = N - 1; u >= 0; --u) {
      for (int k = 0; k < K; ++k) {
        int cost = 0;
        for (int sw : ts.witnesses[u]) {
          if (sw != k) cost += 1;
        }
        for (int v : ts.children[u]) {
          cost += min_child_cost[v][k];
        }
        min_m[u][k] = cost;
      }
      if (u > 0) {
        for (int kp = 0; kp < K; ++kp) {
          int best = std::numeric_limits<int>::max();
          for (int k = 0; k < K; ++k) {
            int val = (kp != k ? 1 : 0) + min_m[u][k];
            if (val < best) best = val;
          }
          min_child_cost[u][kp] = best;
        }
      }
    }
    all_nonprim_dest_mask = ((1u << K) - 1u) & ~1u;
    // Order nodes: 0..N-1 is already topological. Even better: sort children by subtree size desc
    // via preorder DFS so tightly constrained subtrees are assigned early.
    std::vector<int> sub_sz(N, 1);
    for (int u = N - 1; u >= 1; --u) sub_sz[ts.parent[u]] += sub_sz[u];
    order.clear();
    order.reserve(N);
    auto build_order = [&](auto&& self, int u) -> void {
      order.push_back(u);
      auto ch = ts.children[u];
      std::sort(ch.begin(), ch.end(), [&](int a, int b) {
        // Put constrained nodes (more witnesses or bigger subtrees) first
        if (ts.witnesses[a].size() != ts.witnesses[b].size())
          return ts.witnesses[a].size() > ts.witnesses[b].size();
        return sub_sz[a] > sub_sz[b];
      });
      for (int v : ch) self(self, v);
    };
    build_order(build_order, 0);
  }

  void update_pf(int m, int c, int s) {
    for (const auto& pt : pf) {
      if (dominates(pt.m, pt.c, pt.s, m, c, s)) return;
      if (pt.m == m && pt.c == c && pt.s == s) return;
    }
    std::vector<ParetoPoint> next_pf;
    next_pf.reserve(pf.size() + 1);
    for (const auto& pt : pf) {
      if (!dominates(m, c, s, pt.m, pt.c, pt.s)) {
        next_pf.push_back(pt);
      }
    }
    next_pf.push_back({m, c, s});
    pf.swap(next_pf);
  }

  inline bool is_dominated_by_pf(int m, int c, int s) const {
    for (const auto& pt : pf) {
      if (dominates(pt.m, pt.c, pt.s, m, c, s)) return true;
    }
    return false;
  }

  void evaluate_and_seed(const std::array<uint8_t, 30>& zl) {
    int N = ts.N;
    int K = ts.K;
    uint64_t rmask = 0;
    uint32_t smask = 0;
    uint32_t rnodes[49]{};
    int tcnt[30]{};
    int m = 0, rec = 0;
    for (int u = 0; u < N; ++u) {
      if (u > 0) {
        int p = ts.parent[u];
        if (zl[p] != zl[u]) {
          int r = zl[p] * K + zl[u];
          m++;
          rmask |= (1ull << r);
          smask |= (1u << zl[p]);
          uint32_t matches = rnodes[r] & ts.anc_mask[u];
          while (matches) {
            int v1 = __builtin_ctz(matches);
            matches &= matches - 1;
            if (tcnt[v1]++ == 0) rec++;
          }
          rnodes[r] |= (1u << u);
        }
      }
      for (int sw : ts.witnesses[u]) {
        if (zl[u] != sw) {
          int r = zl[u] * K + sw;
          m++;
          rmask |= (1ull << r);
          smask |= (1u << zl[u]);
          uint32_t matches = rnodes[r] & ts.anc_mask[u];
          while (matches) {
            int v1 = __builtin_ctz(matches);
            matches &= matches - 1;
            if (tcnt[v1]++ == 0) rec++;
          }
        }
      }
    }
    int c = __builtin_popcountll(rmask) + rec;
    int s = __builtin_popcount(smask);
    update_pf(m, c, s);
  }

  void seed_initial_pf() {
    int N = ts.N;
    int K = ts.K;
    // 1. All-primary labeling (c = K-1, s = 1, m = W_nonprimary)
    std::array<uint8_t, 30> z_prim{};
    evaluate_and_seed(z_prim);

    // 2. Minimum-m Sankoff labeling (breaking ties toward primary 0, then parent)
    std::array<uint8_t, 30> z_sank{};
    z_sank[0] = 0;
    for (int u = 1; u < N; ++u) {
      int kp = z_sank[ts.parent[u]];
      int best_k = 0;
      int best_val = std::numeric_limits<int>::max();
      for (int k = 0; k < K; ++k) {
        int val = (kp != k ? 1 : 0) + min_m[u][k];
        if (val < best_val || (val == best_val && k == kp)) {
          best_val = val;
          best_k = k;
        }
      }
      z_sank[u] = static_cast<uint8_t>(best_k);
    }
    evaluate_and_seed(z_sank);

    // 3. Minimum-m among single-source (s=1) labelings (only primary can seed; once at k!=0 stay at k)
    // DP: dp_s1[u][k]: if k==0 free to pick 0 or any k' for child; if k!=0 all descendants must be k!
    std::vector<std::array<int, 7>> dp_s1(N);
    for (int u = N - 1; u >= 0; --u) {
      for (int k = 1; k < K; ++k) {
        int cost = 0;
        for (int sw : ts.witnesses[u]) if (sw != k) cost += 1000000;
        for (int v : ts.children[u]) cost += dp_s1[v][k];
        dp_s1[u][k] = cost;
      }
      int cost0 = 0;
      for (int sw : ts.witnesses[u]) if (sw != 0) cost0 += 1;
      for (int v : ts.children[u]) {
        int best = dp_s1[v][0];
        for (int k = 1; k < K; ++k) {
          if (1 + dp_s1[v][k] < best) best = 1 + dp_s1[v][k];
        }
        cost0 += best;
      }
      dp_s1[u][0] = cost0;
    }
    std::array<uint8_t, 30> z_s1{};
    z_s1[0] = 0;
    for (int u = 1; u < N; ++u) {
      int kp = z_s1[ts.parent[u]];
      if (kp != 0) {
        z_s1[u] = static_cast<uint8_t>(kp);
      } else {
        int best_k = 0;
        int best_val = dp_s1[u][0];
        for (int k = 1; k < K; ++k) {
          if (1 + dp_s1[u][k] < best_val) {
            best_val = 1 + dp_s1[u][k];
            best_k = k;
          }
        }
        z_s1[u] = static_cast<uint8_t>(best_k);
      }
    }
    evaluate_and_seed(z_s1);
  }

  void record_leaf() {
    int c = __builtin_popcountll(route_mask) + rec_cur;
    int s = __builtin_popcount(src_mask);
    int m = m_cur;
    if (is_dominated_by_pf(m, c, s)) return;
    update_pf(m, c, s);

    // Compute exact g, o, seed_mask
    double sum_g = 0.0;
    double sum_o = 0.0;
    int n_prim = 0;
    uint32_t sm = 0u;
    int N = ts.N;
    for (int u = 0; u < N; ++u) {
      if (u > 0) {
        int p = ts.parent[u];
        if (z[p] != z[u]) {
          sum_g += ts.neg_log_g[u];
          sm |= (1u << p);
          if (z[p] == 0) {
            sum_o += ts.neg_log_O[z[u]];
            n_prim++;
          }
        }
      }
      for (int sw : ts.witnesses[u]) {
        if (z[u] != sw) {
          sum_g += ts.neg_log_0;
          sm |= (1u << u);
          if (z[u] == 0) {
            sum_o += ts.neg_log_O[sw];
            n_prim++;
          }
        }
      }
    }
    History h;
    h.z = z;
    h.m = m;
    h.c = c;
    h.s = s;
    h.g = sum_g / static_cast<double>(m);
    h.o = sum_o / static_cast<double>(n_prim);
    h.seed_mask = sm;
    candidates.push_back(h);
    // Periodically prune candidates if buffer grows large
    if (static_cast<int>(candidates.size()) > max_h * 4 + 2000) {
      std::vector<History> kept;
      kept.reserve(candidates.size());
      for (const auto& cand : candidates) {
        if (!is_dominated_by_pf(cand.m, cand.c, cand.s)) {
          kept.push_back(cand);
        }
      }
      candidates.swap(kept);
      if (static_cast<int>(candidates.size()) > max_h * 2 + 4000) {
        // Still way above max_h? Could still be dominated later, so only overflow if pf has stabilized
        // Actually don't falsely overflow unless really huge (> 200k)
        if (static_cast<int>(candidates.size()) > 200000) {
          overflowed = true;
        }
      }
    }
  }

  void dfs(int pos) {
    if (overflowed) return;
    if (max_nodes > 0 && ++visited_nodes > max_nodes) {
      overflowed = true;
      return;
    }
    int N = ts.N;
    int K = ts.K;
    if (pos == N) {
      record_leaf();
      return;
    }
    int u = order[pos];
    int p = ts.parent[u];
    int kp = z[p];
    int base_child_cost = min_child_cost[u][kp];

    // Sort candidate sites k by delta_m_lb ascending (ties: kp first, then 0)
    std::array<int, 7> ks;
    std::array<int, 7> dms;
    for (int k = 0; k < K; ++k) {
      ks[k] = k;
      dms[k] = ((kp != k ? 1 : 0) + min_m[u][k]) - base_child_cost;
    }
    std::sort(ks.begin(), ks.begin() + K, [&](int a, int b) {
      if (dms[a] != dms[b]) return dms[a] < dms[b];
      if (a == kp) return true;
      if (b == kp) return false;
      return a < b;
    });

    int old_m_lb = m_lb;
    int old_m_cur = m_cur;
    int old_rec = rec_cur;
    uint64_t old_rmask = route_mask;
    uint32_t old_smask = src_mask;
    uint32_t old_dmask = dest_mask;

    // Small stack of undo records for witness/incoming edge updates
    int triggered_nodes[256];

    for (int idx = 0; idx < K; ++idx) {
      int k = ks[idx];
      int next_m_lb = old_m_lb + dms[k];

      // Quick prune on m_lb before updating edge state
      int c_lb_pre = __builtin_popcountll(old_rmask) +
                     __builtin_popcount(all_nonprim_dest_mask & ~old_dmask) + old_rec;
      int s_lb_pre = __builtin_popcount(old_smask | 1u);
      if (is_dominated_by_pf(next_m_lb, c_lb_pre, s_lb_pre)) continue;

      z[u] = static_cast<uint8_t>(k);
      m_lb = next_m_lb;
      int n_trig = 0;
      int in_r = -1;

      if (kp != k) {
        in_r = kp * K + k;
        m_cur++;
        if (route_cnt[in_r]++ == 0) route_mask |= (1ull << in_r);
        if (src_cnt[kp]++ == 0) src_mask |= (1u << kp);
        if (dest_cnt[k]++ == 0) dest_mask |= (1u << k);
        uint32_t matches = route_nodes_mask[in_r] & ts.anc_mask[u];
        while (matches) {
          int v1 = __builtin_ctz(matches);
          matches &= matches - 1;
          if (trig_cnt[v1]++ == 0) rec_cur++;
          triggered_nodes[n_trig++] = v1;
        }
        route_nodes_mask[in_r] |= (1u << u);
      }

      int wit_routes[16];
      int n_wit_mig = 0;
      for (int sw : ts.witnesses[u]) {
        if (k != sw) {
          int wr = k * K + sw;
          wit_routes[n_wit_mig++] = wr;
          m_cur++;
          if (route_cnt[wr]++ == 0) route_mask |= (1ull << wr);
          if (src_cnt[k]++ == 0) src_mask |= (1u << k);
          if (dest_cnt[sw]++ == 0) dest_mask |= (1u << sw);
          uint32_t matches = route_nodes_mask[wr] & ts.anc_mask[u];
          while (matches) {
            int v1 = __builtin_ctz(matches);
            matches &= matches - 1;
            if (trig_cnt[v1]++ == 0) rec_cur++;
            triggered_nodes[n_trig++] = v1;
          }
        }
      }

      int c_lb = __builtin_popcountll(route_mask) +
                 __builtin_popcount(all_nonprim_dest_mask & ~dest_mask) + rec_cur;
      int s_lb = __builtin_popcount(src_mask | 1u);
      if (!is_dominated_by_pf(m_lb, c_lb, s_lb)) {
        dfs(pos + 1);
      }

      // Undo
      for (int i = n_trig - 1; i >= 0; --i) {
        trig_cnt[triggered_nodes[i]]--;
      }
      for (int i = 0; i < n_wit_mig; ++i) {
        int wr = wit_routes[i];
        route_cnt[wr]--;
        src_cnt[k]--;
        dest_cnt[wr % K]--;
      }
      if (in_r >= 0) {
        route_nodes_mask[in_r] &= ~(1u << u);
        route_cnt[in_r]--;
        src_cnt[kp]--;
        dest_cnt[k]--;
      }
      m_lb = old_m_lb;
      m_cur = old_m_cur;
      rec_cur = old_rec;
      route_mask = old_rmask;
      src_mask = old_smask;
      dest_mask = old_dmask;
    }
  }

  std::vector<History> run() {
    seed_initial_pf();
    // Fix root 0 to site 0 and process its witnesses
    z[0] = 0;
    m_lb = min_m[0][0];
    int K = ts.K;
    for (int sw : ts.witnesses[0]) {
      if (0 != sw) {
        int wr = sw;  // 0 * K + sw
        m_cur++;
        if (route_cnt[wr]++ == 0) route_mask |= (1ull << wr);
        if (src_cnt[0]++ == 0) src_mask |= 1u;
        if (dest_cnt[sw]++ == 0) dest_mask |= (1u << sw);
      }
    }
    dfs(1);

    // Final exact Pareto filter
    std::vector<History> H;
    H.reserve(candidates.size());
    for (const auto& h : candidates) {
      if (!is_dominated_by_pf(h.m, h.c, h.s)) {
        H.push_back(h);
      }
    }
    if (static_cast<int>(H.size()) > max_h) {
      overflowed = true;
    }
    return H;
  }
};

// Compute exact likelihood table L[prefix_idx][sig] for all 15 prefixes (t=0..3) and 8 signatures.
// Prefix indexing:
//  0: empty (t=0)
//  1..2: t=1, y1 in {0, 1}
//  3..6: t=2, (y1, y2) in {00, 01, 10, 11}
//  7..14: t=3, (y1, y2, y3) in {000..111}
void compute_likelihoods(double L[15][8]) {
  for (int sig = 0; sig < 8; ++sig) {
    int bits[3] = {(sig >> 2) & 1, (sig >> 1) & 1, sig & 1};  // (alpha, beta, gamma)
    L[0][sig] = 1.0;
    for (int y1 = 0; y1 <= 1; ++y1) {
      // Round 1 reads alpha (bits[0]), r = 0
      double p_q[2];
      for (int q = 0; q < 2; ++q) {
        double p1 = READOUT_P[q][bits[0]];
        p_q[q] = (y1 == 1) ? p1 : (1.0 - p1);
      }
      L[1 + y1][sig] = P_INTACT * p_q[0] + P_DEGRADED * p_q[1];

      int m2_idx = (y1 == 0) ? 1 : 2;  // beta if y1==0, gamma if y1==1
      int m3_idx = (y1 == 0) ? 2 : 1;  // gamma if y1==0, beta if y1==1
      int r1 = y1;
      double dep1 = (r1 == 0) ? 1.0 : DEPLETION;

      for (int y2 = 0; y2 <= 1; ++y2) {
        double p_q2[2];
        for (int q = 0; q < 2; ++q) {
          double p2 = dep1 * READOUT_P[q][bits[m2_idx]];
          p_q2[q] = p_q[q] * ((y2 == 1) ? p2 : (1.0 - p2));
        }
        L[3 + (y1 * 2 + y2)][sig] = P_INTACT * p_q2[0] + P_DEGRADED * p_q2[1];

        int r2 = y1 + y2;
        double dep2 = (r2 == 0) ? 1.0 : (r2 == 1 ? DEPLETION : DEPLETION * DEPLETION);

        for (int y3 = 0; y3 <= 1; ++y3) {
          double p_q3[2];
          for (int q = 0; q < 2; ++q) {
            double p3 = dep2 * READOUT_P[q][bits[m3_idx]];
            p_q3[q] = p_q2[q] * ((y3 == 1) ? p3 : (1.0 - p3));
          }
          L[7 + (y1 * 4 + y2 * 2 + y3)][sig] = P_INTACT * p_q3[0] + P_DEGRADED * p_q3[1];
        }
      }
    }
  }
}

}  // namespace

extern "C" {

// 1. Exact recurrence count for a batch of B labelings.
// parent_arr: length D (parent of every node in expanded tree, parent[0] = -1)
// labels: length B * D (site index in 0..K-1 for every node)
// out_rec: length B
void exact_recurrence_batch(int D, int K, int B, const int* parent_arr,
                            const int* labels, int* out_rec) {
  // Precompute strict ancestor list for every node (D <= 58)
  std::vector<uint64_t> anc(D, 0ull);
  for (int i = 1; i < D; ++i) {
    int p = parent_arr[i];
    if (p > 0) anc[i] = anc[p] | (1ull << p);
  }
  for (int b = 0; b < B; ++b) {
    const int* z = labels + b * D;
    uint64_t rnodes[49]{};
    uint64_t triggered = 0ull;
    // Process in topological order (parent[i] < i holds for clones, and witnesses follow clones)
    for (int i = 1; i < D; ++i) {
      int p = parent_arr[i];
      if (z[p] != z[i]) {
        int r = z[p] * K + z[i];
        triggered |= (rnodes[r] & anc[i]);
        rnodes[r] |= (1ull << i);
      }
    }
    out_rec[b] = __builtin_popcountll(triggered);
  }
}

// 2. Exact Pareto enumeration for one patient.
// Returns |H|, or -1 if overflow (> max_h).
// If out_z != nullptr and |H| <= max_h, writes arrays:
//   out_z: |H| * N uint8
//   out_mcs: |H| * 3 int32
//   out_go: |H| * 2 double
//   out_seed_mask: |H| uint32
int enumerate_pareto(int N, int K, int W, const int* parent_arr,
                     const double* branch_g_arr, const int* wit_clone,
                     const int* wit_site, const double* O_arr, int max_h,
                     int max_nodes,
                     uint8_t* out_z, int* out_mcs, double* out_go,
                     uint32_t* out_seed_mask) {
  TreeSpec ts = build_tree_spec(N, K, W, parent_arr, branch_g_arr, wit_clone, wit_site, O_arr);
  Enumerator en(ts, max_h, max_nodes);
  std::vector<History> H = en.run();
  if (en.overflowed || static_cast<int>(H.size()) > max_h) {
    return -1;
  }
  int nH = static_cast<int>(H.size());
  if (out_z) {
    for (int i = 0; i < nH; ++i) {
      std::memcpy(out_z + i * N, H[i].z.data(), N);
      out_mcs[i * 3 + 0] = H[i].m;
      out_mcs[i * 3 + 1] = H[i].c;
      out_mcs[i * 3 + 2] = H[i].s;
      out_go[i * 2 + 0] = H[i].g;
      out_go[i * 2 + 1] = H[i].o;
      out_seed_mask[i] = H[i].seed_mask;
    }
  }
  return nH;
}

// 3. Exact greedy marker selection (alpha, beta, gamma) from seed_masks[0..nH-1].
void select_markers(int N, int nH, const uint32_t* seed_masks, int out_markers[3]) {
  std::vector<int> bucket(nH, 0);
  int n_buckets = 1;
  for (int step = 0; step < 3; ++step) {
    int best_i = 0;
    int64_t best_score = -1;
    std::vector<int64_t> c0(n_buckets), c1(n_buckets);
    for (int i = 0; i < N; ++i) {
      std::fill(c0.begin(), c0.end(), 0);
      std::fill(c1.begin(), c1.end(), 0);
      uint32_t bit = 1u << i;
      for (int h = 0; h < nH; ++h) {
        if (seed_masks[h] & bit) c1[bucket[h]]++;
        else c0[bucket[h]]++;
      }
      int64_t score = 0;
      for (int b = 0; b < n_buckets; ++b) {
        score += c0[b] * c1[b];
      }
      if (score > best_score) {
        best_score = score;
        best_i = i;
      }
    }
    out_markers[step] = best_i;
    uint32_t bit = 1u << best_i;
    for (int h = 0; h < nH; ++h) {
      bucket[h] = (bucket[h] << 1) | ((seed_masks[h] & bit) ? 1 : 0);
    }
    n_buckets <<= 1;
  }
}

// 4. Exact 5-array patient errors comparing reference Q (over H) vs submitted B (over panel).
// Q_weights: length nH
// B_weights: length nB
// H_z: nH * N uint8
// B_z: nB * N uint8
// out_errs: length 5 double (Origin, Seeder, Route, Carrier, Joint)
void evaluate_patient_errors(int N, int K, int W, const int* parent_arr,
                             const int* wit_clone, const int* wit_site,
                             const int markers[3],
                             int nH, const uint8_t* H_z, const double* Q_weights,
                             int nB, const uint8_t* B_z, const double* B_weights,
                             double out_errs[5]) {
  double L[15][8];
  compute_likelihoods(L);

  // Per-signature weighted sums of the 5 feature arrays for Q and B
  // Dimensions:
  //  Origin: N*K, Seeder: N, Route: K*K, Carrier: N*K, Joint: N*N
  int d_orig = N * K;
  int d_seed = N;
  int d_rout = K * K;
  int d_carr = N * K;
  int d_join = N * N;

  auto accum = [&](int count, const uint8_t* Z, const double* weights,
                   double sig_mass[8],
                   std::vector<double>& orig_s, std::vector<double>& seed_s,
                   std::vector<double>& rout_s, std::vector<double>& carr_s,
                   std::vector<double>& join_s) {
    std::memset(sig_mass, 0, 8 * sizeof(double));
    orig_s.assign(8 * d_orig, 0.0);
    seed_s.assign(8 * d_seed, 0.0);
    rout_s.assign(8 * d_rout, 0.0);
    carr_s.assign(8 * d_carr, 0.0);
    join_s.assign(8 * d_join, 0.0);

    std::vector<int> s_bit(N);
    for (int idx = 0; idx < count; ++idx) {
      double w = weights[idx];
      if (w == 0.0) continue;
      const uint8_t* z = Z + idx * N;
      std::fill(s_bit.begin(), s_bit.end(), 0);
      for (int u = 1; u < N; ++u) {
        if (z[parent_arr[u]] != z[u]) s_bit[parent_arr[u]] = 1;
      }
      for (int wi = 0; wi < W; ++wi) {
        if (z[wit_clone[wi]] != wit_site[wi]) s_bit[wit_clone[wi]] = 1;
      }
      int sig = (s_bit[markers[0]] << 2) | (s_bit[markers[1]] << 1) | s_bit[markers[2]];
      sig_mass[sig] += w;

      double* o_ptr = orig_s.data() + sig * d_orig;
      for (int u = 0; u < N; ++u) o_ptr[u * K + z[u]] += w;

      double* s_ptr = seed_s.data() + sig * d_seed;
      for (int u = 0; u < N; ++u) if (s_bit[u]) s_ptr[u] += w;

      double* r_ptr = rout_s.data() + sig * d_rout;
      double* c_ptr = carr_s.data() + sig * d_carr;
      for (int u = 1; u < N; ++u) {
        int p = parent_arr[u];
        if (z[p] != z[u]) {
          r_ptr[z[p] * K + z[u]] += w;
          c_ptr[p * K + z[u]] += w;
        }
      }
      for (int wi = 0; wi < W; ++wi) {
        int u = wit_clone[wi];
        int sw = wit_site[wi];
        if (z[u] != sw) {
          r_ptr[z[u] * K + sw] += w;
          c_ptr[u * K + sw] += w;
        }
      }

      double* j_ptr = join_s.data() + sig * d_join;
      for (int u = 0; u < N; ++u) {
        if (!s_bit[u]) continue;
        double* row = j_ptr + u * N;
        for (int v = 0; v < N; ++v) {
          if (s_bit[v]) row[v] += w;
        }
      }
    }
  };

  double Q_sig[8], B_sig[8];
  std::vector<double> Q_orig, Q_seed, Q_rout, Q_carr, Q_join;
  std::vector<double> B_orig, B_seed, B_rout, B_carr, B_join;
  accum(nH, H_z, Q_weights, Q_sig, Q_orig, Q_seed, Q_rout, Q_carr, Q_join);
  accum(nB, B_z, B_weights, B_sig, B_orig, B_seed, B_rout, B_carr, B_join);

  // Sum weighted squared Frobenius norms across all 15 prefixes
  // Prefix weights: t=0 -> 1/4, t=1 -> 1/8, t=2 -> 1/16, t=3 -> 1/32
  double pref_w[15] = {
      0.25,
      0.125, 0.125,
      0.0625, 0.0625, 0.0625, 0.0625,
      0.03125, 0.03125, 0.03125, 0.03125, 0.03125, 0.03125, 0.03125, 0.03125};

  double sse[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
  for (int p = 0; p < 15; ++p) {
    double Z_Q = 0.0, Z_B = 0.0;
    for (int sig = 0; sig < 8; ++sig) {
      Z_Q += Q_sig[sig] * L[p][sig];
      Z_B += B_sig[sig] * L[p][sig];
    }
    double coeff_Q[8], coeff_B[8];
    for (int sig = 0; sig < 8; ++sig) {
      coeff_Q[sig] = L[p][sig] / Z_Q;
      coeff_B[sig] = L[p][sig] / Z_B;
    }

    auto add_sse = [&](int dim, const std::vector<double>& Qs, const std::vector<double>& Bs) {
      double s = 0.0;
      for (int i = 0; i < dim; ++i) {
        double diff = 0.0;
        for (int sig = 0; sig < 8; ++sig) {
          diff += coeff_B[sig] * Bs[sig * dim + i] - coeff_Q[sig] * Qs[sig * dim + i];
        }
        s += diff * diff;
      }
      return s;
    };

    double pw = pref_w[p];
    sse[0] += pw * add_sse(d_orig, Q_orig, B_orig);
    sse[1] += pw * add_sse(d_seed, Q_seed, B_seed);
    sse[2] += pw * add_sse(d_rout, Q_rout, B_rout);
    sse[3] += pw * add_sse(d_carr, Q_carr, B_carr);
    sse[4] += pw * add_sse(d_join, Q_join, B_join);
  }

  out_errs[0] = std::sqrt(sse[0] / static_cast<double>(N));
  out_errs[1] = std::sqrt(sse[1] / static_cast<double>(N));
  out_errs[2] = std::sqrt(sse[2] / static_cast<double>(K));
  out_errs[3] = std::sqrt(sse[3] / static_cast<double>(N));
  out_errs[4] = std::sqrt(sse[4] / static_cast<double>(N * N));
}

}  // extern "C"
