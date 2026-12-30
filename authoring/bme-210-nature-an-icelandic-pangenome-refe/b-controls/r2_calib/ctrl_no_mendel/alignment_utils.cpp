#include <algorithm> // std::max_element
#include <cassert>
#include <cmath> // std::exp, std::log1p
#include <cstdint>
#include <limits>
#include <vector>

namespace panel
{
double add_log(double const x, double const y)
{
  assert(not std::isinf(x));
  assert(not std::isinf(y));

  return x > y ? x + std::log1p(std::exp(y - x)) : y + std::log1p(std::exp(x - y));
}

void add_log_ref(double & x, double const y)
{
  assert(not std::isinf(x));
  assert(not std::isinf(y));

  x = x > y ? x + std::log1p(std::exp(y - x)) : y + std::log1p(std::exp(x - y));
}

template <typename T>
double log_sum(std::vector<T> const & vals)
{
  assert(vals.size() > 0);
  auto max_it = std::max_element(vals.begin(), vals.end());
  double sum_exp{0.0};

  for (auto it = vals.begin(); it != vals.end(); ++it)
  {
    if (it == max_it)
      continue;

    sum_exp += std::exp(*it - *max_it);
  }

  return *max_it + std::log1p(sum_exp);
}

template <typename T>
double log_sum_base(std::vector<T> const & vals, double const base)
{
  assert(vals.size() > 0);

  if (base >= 0)
  {
    auto max_it = std::max_element(vals.begin(), vals.end());
    double sum_exp{0.0};

    for (auto it = vals.begin(); it != vals.end(); ++it)
    {
      if (it == max_it)
        continue;

      sum_exp += std::exp(static_cast<double>(*it) * base - static_cast<double>(*max_it) * base);
    }

    return static_cast<double>(*max_it) * base + std::log1p(sum_exp);
  }
  else
  {
    auto max_it = std::min_element(vals.begin(), vals.end());
    double sum_exp{0.0};

    for (auto it = vals.begin(); it != vals.end(); ++it)
    {
      if (it == max_it)
        continue;

      sum_exp += std::exp(static_cast<double>(*it) * base - static_cast<double>(*max_it) * base);
    }

    return static_cast<double>(*max_it) * base + std::log1p(sum_exp);
  }
}

template <typename T>
double log_sum_max_first(std::vector<T> const & vals)
{
  assert(vals.size() > 0);
  assert(vals.begin() == std::max_element(vals.begin(), vals.end()));

  double sum_exp{0.0};

  for (int i{1}; i < static_cast<int>(vals.size()); ++i)
    sum_exp += std::exp(vals[i] - vals[0]);

  return vals[0] + std::log1p(sum_exp);
}

double subtract_log(double const x, double const y)
{
  assert(y <= x);
  assert(not std::isinf(y));
  return x + std::log1p(-std::exp(y - x));
}

double phred_to_prob(double const phred)
{
  return std::pow(10.0, -phred / 10.0);
}

double prob_to_phred(double prob_error)
{
  return -10.0 * std::log10(prob_error);
}

template double log_sum(std::vector<double> const & vals);
template double log_sum(std::vector<float> const & vals);
template double log_sum(std::vector<int> const & vals);
template double log_sum(std::vector<int64_t> const & vals);

template double log_sum_max_first(std::vector<double> const & vals);

template double log_sum_base(std::vector<double> const & vals, double base);
template double log_sum_base(std::vector<uint8_t> const & vals, double base);
} // namespace panel

#include "kernel.hpp"
#include <array>
#include <numeric>

namespace panel {
namespace {

constexpr double kNegInf = -1e300;

struct PulsePre {
    int p_idx;
    int begin;
    int count;
    bool is_first;
    double collision;
    // Scaled emission weights (all divided by exp(log_scale))
    double log_scale;
    std::vector<double> wash;       // [K]: (1 - coll) * prod ev[i][u] (or prod ev[i][u] if is_first)
    std::vector<double> carry0;     // [K*K]: v*K + u -> coll * P(obs, end=0(v) | v, u)
    std::vector<double> carry1;     // [K*K]: v*K + u -> coll * P(obs, end=1(u) | v, u)
    const Partition* part;
};

PulsePre build_pulse_pre(const Family& fam, int p_idx, bool is_first) {
    const Partition& p = fam.partitions[p_idx];
    int K = fam.loci * fam.h;
    PulsePre pre;
    pre.p_idx = p_idx;
    pre.begin = p.begin;
    pre.count = p.count;
    pre.is_first = is_first;
    pre.collision = is_first ? 0.0 : p.collision;
    pre.part = &p;
    pre.wash.assign(K, 0.0);
    pre.carry0.assign(K * K, 0.0);
    pre.carry1.assign(K * K, 0.0);

    // Compute per-fragment scale (max evidence in row, floored at 1e-300) to avoid underflow
    std::vector<double> fscale(p.count, 1.0);
    double lscale = 0.0;
    for (int i = 0; i < p.count; ++i) {
        double mx = 0.0;
        for (int c = 0; c < K; ++c) mx = std::max(mx, fam.evidence[p.begin + i][c]);
        if (mx <= 1e-300) mx = 1.0;
        fscale[i] = 1.0 / mx;
        lscale += std::log(mx);
    }
    pre.log_scale = lscale;

    double w_factor = is_first ? 1.0 : (1.0 - p.collision);
    for (int u = 0; u < K; ++u) {
        double prod = w_factor;
        for (int i = 0; i < p.count; ++i) {
            prod *= fam.evidence[p.begin + i][u] * fscale[i];
        }
        pre.wash[u] = prod;
    }

    if (!is_first && p.collision > 0.0) {
        for (int v = 0; v < K; ++v) {
            for (int u = 0; u < K; ++u) {
                double a0 = fam.evidence[p.begin][v] * fscale[0];
                double a1 = 0.0;
                for (int i = 0; i + 1 < p.count; ++i) {
                    double sw = p.switch_prob[i];
                    double st = 1.0 - sw;
                    double n0 = (a0 * st + a1 * sw) * (fam.evidence[p.begin + i + 1][v] * fscale[i + 1]);
                    double n1 = (a0 * sw + a1 * st) * (fam.evidence[p.begin + i + 1][u] * fscale[i + 1]);
                    a0 = n0;
                    a1 = n1;
                }
                pre.carry0[v * K + u] = p.collision * a0;
                pre.carry1[v * K + u] = p.collision * a1;
            }
        }
    }
    return pre;
}

// Compute log likelihood of one train given unordered genotype cols[0..2L-1] (sorted per locus).
// If post_weight > 0, also runs backward pass and accumulates into gamma_wash[t][u], gamma_c0[t][v*K+u], gamma_c1[t][v*K+u].
double eval_train(int L, int K, const std::vector<PulsePre>& train,
                  const int* cols, // 2L columns, pairs (cols[2l], cols[2l+1]) with cols[2l] <= cols[2l+1]
                  bool do_backward, double post_weight,
                  std::vector<std::vector<double>>& gamma_wash,
                  std::vector<std::vector<double>>& gamma_c0,
                  std::vector<std::vector<double>>& gamma_c1) {
    int T = static_cast<int>(train.size());
    if (T == 0) return 0.0;
    int D = 2 * L;

    // Extract distinct columns in this genotype (at most 2L <= 8)
    int ucols[8];
    int U = 0;
    int col_to_u[18];
    for (int i = 0; i < D; ++i) {
        int c = cols[i];
        bool found = false;
        for (int u = 0; u < U; ++u) {
            if (ucols[u] == c) { found = true; break; }
        }
        if (!found) {
            col_to_u[c] = U;
            ucols[U++] = c;
        }
    }

    // Build canonical remaining-count states per locus:
    // If homo (cols[2l] == cols[2l+1]): 3 states (0, 1, 2 remaining)
    // If het (cols[2l] < cols[2l+1]): 4 states (bitmask 0..3)
    int radix[4];
    int stride[4];
    bool is_hom[4];
    int n_rem = 1;
    for (int l = 0; l < L; ++l) {
        is_hom[l] = (cols[2 * l] == cols[2 * l + 1]);
        radix[l] = is_hom[l] ? 3 : 4;
        stride[l] = n_rem;
        n_rem *= radix[l];
    }
    int full_rem = 0;
    for (int l = 0; l < L; ++l) {
        full_rem += (is_hom[l] ? 2 : 3) * stride[l];
    }

    // Pre-decode per-rem state: popcount (total remaining templates)
    // Group rem states by number of elapsed draws t (so remaining = D - t)
    std::vector<int> rem_by_t[9];
    for (int r = 0; r < n_rem; ++r) {
        int rem_cnt = 0;
        int tmp = r;
        for (int l = 0; l < L; ++l) {
            int d = tmp % radix[l];
            tmp /= radix[l];
            if (is_hom[l]) rem_cnt += d;
            else rem_cnt += ((d & 1) + ((d >> 1) & 1));
        }
        int elapsed = D - rem_cnt;
        if (elapsed >= 0 && elapsed <= T) rem_by_t[elapsed].push_back(r);
    }

    // Forward DP: alpha[t][r * U + v_u] for t = 1..T
    // Store full alpha layers only if do_backward
    std::vector<std::vector<double>> alpha;
    if (do_backward) alpha.resize(T + 1);
    std::vector<double> cur, nxt;
    std::vector<double> layer_scale(T, 1.0);
    double log_ll = 0.0;

    // t = 0 (first pulse)
    {
        const PulsePre& pp = train[0];
        const Row& cap = pp.part->capture;
        log_ll += pp.log_scale;

        double Z = 0.0;
        for (int l = 0; l < L; ++l) {
            Z += cap[cols[2 * l]] + cap[cols[2 * l + 1]];
        }
        double invZ = 1.0 / Z;

        nxt.assign(n_rem * U, 0.0);
        double max_v = 0.0;
        for (int l = 0; l < L; ++l) {
            if (is_hom[l]) {
                int c = cols[2 * l];
                int u = col_to_u[c];
                int nr = full_rem - stride[l];
                double val = (2.0 * cap[c] * invZ) * pp.wash[c];
                nxt[nr * U + u] += val;
                if (nxt[nr * U + u] > max_v) max_v = nxt[nr * U + u];
            } else {
                int c0 = cols[2 * l], c1 = cols[2 * l + 1];
                int u0 = col_to_u[c0], u1 = col_to_u[c1];
                int nr0 = full_rem - 1 * stride[l];
                int nr1 = full_rem - 2 * stride[l];
                double v0 = (cap[c0] * invZ) * pp.wash[c0];
                double v1 = (cap[c1] * invZ) * pp.wash[c1];
                nxt[nr0 * U + u0] += v0;
                nxt[nr1 * U + u1] += v1;
                if (nxt[nr0 * U + u0] > max_v) max_v = nxt[nr0 * U + u0];
                if (nxt[nr1 * U + u1] > max_v) max_v = nxt[nr1 * U + u1];
            }
        }
        if (max_v <= 0.0) return kNegInf;
        double inv_m = 1.0 / max_v;
        layer_scale[0] = inv_m;
        log_ll += std::log(max_v);
        for (int r : rem_by_t[1]) {
            for (int u = 0; u < U; ++u) nxt[r * U + u] *= inv_m;
        }
        if (do_backward) alpha[1] = nxt;
        cur.swap(nxt);
    }

    // t = 1 .. T-1
    for (int t = 1; t < T; ++t) {
        const PulsePre& pp = train[t];
        const Row& cap = pp.part->capture;
        log_ll += pp.log_scale;

        nxt.assign(n_rem * U, 0.0);
        double max_v = 0.0;
        for (int r : rem_by_t[t]) {
            // Check if any alpha[r, v] > 0
            bool any = false;
            for (int vu = 0; vu < U; ++vu) {
                if (cur[r * U + vu] > 0.0) { any = true; break; }
            }
            if (!any) continue;

            // Decode remaining per locus and compute Z
            int dig[4];
            int tmp = r;
            double Z = 0.0;
            for (int l = 0; l < L; ++l) {
                dig[l] = tmp % radix[l];
                tmp /= radix[l];
                if (is_hom[l]) {
                    if (dig[l] > 0) Z += dig[l] * cap[cols[2 * l]];
                } else {
                    if (dig[l] & 1) Z += cap[cols[2 * l]];
                    if (dig[l] & 2) Z += cap[cols[2 * l + 1]];
                }
            }
            double invZ = 1.0 / Z;

            // Enumerate possible fresh draws
            for (int l = 0; l < L; ++l) {
                int draws_c[2], draws_nr[2];
                double draws_p[2];
                int nd = 0;
                if (is_hom[l]) {
                    if (dig[l] > 0) {
                        draws_c[0] = cols[2 * l];
                        draws_nr[0] = r - stride[l];
                        draws_p[0] = dig[l] * cap[draws_c[0]] * invZ;
                        nd = 1;
                    }
                } else {
                    if (dig[l] & 1) {
                        draws_c[nd] = cols[2 * l];
                        draws_nr[nd] = r - stride[l];
                        draws_p[nd] = cap[draws_c[nd]] * invZ;
                        ++nd;
                    }
                    if (dig[l] & 2) {
                        draws_c[nd] = cols[2 * l + 1];
                        draws_nr[nd] = r - 2 * stride[l];
                        draws_p[nd] = cap[draws_c[nd]] * invZ;
                        ++nd;
                    }
                }
                for (int di = 0; di < nd; ++di) {
                    int uc = draws_c[di];
                    int uu = col_to_u[uc];
                    int nr = draws_nr[di];
                    double dp = draws_p[di];
                    double w_u = pp.wash[uc];
                    for (int vu = 0; vu < U; ++vu) {
                        double a = cur[r * U + vu];
                        if (a <= 0.0) continue;
                        int vc = ucols[vu];
                        double base = a * dp;
                        double to_u = base * (w_u + pp.carry1[vc * K + uc]);
                        double to_v = base * pp.carry0[vc * K + uc];
                        nxt[nr * U + uu] += to_u;
                        nxt[nr * U + vu] += to_v;
                        if (nxt[nr * U + uu] > max_v) max_v = nxt[nr * U + uu];
                        if (nxt[nr * U + vu] > max_v) max_v = nxt[nr * U + vu];
                    }
                }
            }
        }
        if (max_v <= 0.0) return kNegInf;
        double inv_m = 1.0 / max_v;
        layer_scale[t] = inv_m;
        log_ll += std::log(max_v);
        for (int r : rem_by_t[t + 1]) {
            for (int u = 0; u < U; ++u) nxt[r * U + u] *= inv_m;
        }
        if (do_backward) alpha[t + 1] = nxt;
        cur.swap(nxt);
    }

    double sum_end = 0.0;
    for (int r : rem_by_t[T]) {
        for (int u = 0; u < U; ++u) sum_end += cur[r * U + u];
    }
    if (sum_end <= 0.0) return kNegInf;
    log_ll += std::log(sum_end);

    if (!do_backward || post_weight <= 0.0) return log_ll;

    // Backward pass
    std::vector<double> beta(n_rem * U, 0.0), bprev(n_rem * U, 0.0);
    double inv_sum = post_weight / sum_end;
    for (int r : rem_by_t[T]) {
        for (int u = 0; u < U; ++u) beta[r * U + u] = inv_sum;
    }

    for (int t = T - 1; t >= 1; --t) {
        const PulsePre& pp = train[t];
        const Row& cap = pp.part->capture;
        double sc = layer_scale[t];
        bprev.assign(n_rem * U, 0.0);

        for (int r : rem_by_t[t]) {
            int dig[4];
            int tmp = r;
            double Z = 0.0;
            for (int l = 0; l < L; ++l) {
                dig[l] = tmp % radix[l];
                tmp /= radix[l];
                if (is_hom[l]) {
                    if (dig[l] > 0) Z += dig[l] * cap[cols[2 * l]];
                } else {
                    if (dig[l] & 1) Z += cap[cols[2 * l]];
                    if (dig[l] & 2) Z += cap[cols[2 * l + 1]];
                }
            }
            double invZ = 1.0 / Z;

            for (int l = 0; l < L; ++l) {
                int draws_c[2], draws_nr[2];
                double draws_p[2];
                int nd = 0;
                if (is_hom[l]) {
                    if (dig[l] > 0) {
                        draws_c[0] = cols[2 * l];
                        draws_nr[0] = r - stride[l];
                        draws_p[0] = dig[l] * cap[draws_c[0]] * invZ;
                        nd = 1;
                    }
                } else {
                    if (dig[l] & 1) {
                        draws_c[nd] = cols[2 * l];
                        draws_nr[nd] = r - stride[l];
                        draws_p[nd] = cap[draws_c[nd]] * invZ;
                        ++nd;
                    }
                    if (dig[l] & 2) {
                        draws_c[nd] = cols[2 * l + 1];
                        draws_nr[nd] = r - 2 * stride[l];
                        draws_p[nd] = cap[draws_c[nd]] * invZ;
                        ++nd;
                    }
                }
                for (int di = 0; di < nd; ++di) {
                    int uc = draws_c[di];
                    int uu = col_to_u[uc];
                    int nr = draws_nr[di];
                    double dp = draws_p[di] * sc;
                    double w_u = pp.wash[uc];
                    double b_u = beta[nr * U + uu];
                    for (int vu = 0; vu < U; ++vu) {
                        int vc = ucols[vu];
                        double b_v = beta[nr * U + vu];
                        double c0 = pp.carry0[vc * K + uc];
                        double c1 = pp.carry1[vc * K + uc];
                        double contrib_b = dp * ((w_u + c1) * b_u + c0 * b_v);
                        bprev[r * U + vu] += contrib_b;

                        double a = alpha[t][r * U + vu];
                        if (a > 0.0) {
                            double base = a * dp;
                            gamma_wash[t][uc] += base * w_u * b_u;
                            gamma_c0[t][vc * K + uc] += base * c0 * b_v;
                            gamma_c1[t][vc * K + uc] += base * c1 * b_u;
                        }
                    }
                }
            }
        }
        beta.swap(bprev);
    }

    // t = 0 accumulation
    {
        const PulsePre& pp = train[0];
        const Row& cap = pp.part->capture;
        double Z = 0.0;
        for (int l = 0; l < L; ++l) Z += cap[cols[2 * l]] + cap[cols[2 * l + 1]];
        double invZ = 1.0 / Z;
        double sc = layer_scale[0];
        for (int l = 0; l < L; ++l) {
            if (is_hom[l]) {
                int c = cols[2 * l];
                int u = col_to_u[c];
                int nr = full_rem - stride[l];
                gamma_wash[0][c] += (2.0 * cap[c] * invZ * sc) * pp.wash[c] * beta[nr * U + u];
            } else {
                int c0 = cols[2 * l], c1 = cols[2 * l + 1];
                int u0 = col_to_u[c0], u1 = col_to_u[c1];
                int nr0 = full_rem - stride[l];
                int nr1 = full_rem - 2 * stride[l];
                gamma_wash[0][c0] += (cap[c0] * invZ * sc) * pp.wash[c0] * beta[nr0 * U + u0];
                gamma_wash[0][c1] += (cap[c1] * invZ * sc) * pp.wash[c1] * beta[nr1 * U + u1];
            }
        }
    }
    return log_ll;
}

void emit_pulse_origin(const Family& fam, const PulsePre& pp,
                       const std::vector<double>& gw,
                       const std::vector<double>& gc0,
                       const std::vector<double>& gc1,
                       Matrix& origin) {
    int K = fam.loci * fam.h;
    const Partition& p = *pp.part;
    int cnt = p.count;

    // Washout contribution: constant across all fragments in pulse
    for (int u = 0; u < K; ++u) {
        if (gw[u] <= 0.0) continue;
        for (int i = 0; i < cnt; ++i) {
            origin[p.begin + i][u] += gw[u];
        }
    }

    if (pp.is_first || p.collision <= 0.0) return;

    // Per-fragment scaling matching build_pulse_pre
    std::vector<double> fscale(cnt, 1.0);
    for (int i = 0; i < cnt; ++i) {
        double mx = 0.0;
        for (int c = 0; c < K; ++c) mx = std::max(mx, fam.evidence[p.begin + i][c]);
        if (mx <= 1e-300) mx = 1.0;
        fscale[i] = 1.0 / mx;
    }

    std::vector<double> a0(cnt), a1(cnt), b0(cnt), b1(cnt);
    for (int v = 0; v < K; ++v) {
        for (int u = 0; u < K; ++u) {
            double w0 = gc0[v * K + u];
            double w1 = gc1[v * K + u];
            if (w0 <= 0.0 && w1 <= 0.0) continue;

            // Forward inside 2-state HMM
            a0[0] = fam.evidence[p.begin][v] * fscale[0];
            a1[0] = 0.0;
            for (int i = 0; i + 1 < cnt; ++i) {
                double sw = p.switch_prob[i];
                double st = 1.0 - sw;
                a0[i + 1] = (a0[i] * st + a1[i] * sw) * (fam.evidence[p.begin + i + 1][v] * fscale[i + 1]);
                a1[i + 1] = (a0[i] * sw + a1[i] * st) * (fam.evidence[p.begin + i + 1][u] * fscale[i + 1]);
            }
            // Backward initialized so that ending at state 0 contributes total weight w0 and ending at state 1 contributes w1
            b0[cnt - 1] = (a0[cnt - 1] > 0.0) ? (w0 / a0[cnt - 1]) : 0.0;
            b1[cnt - 1] = (a1[cnt - 1] > 0.0) ? (w1 / a1[cnt - 1]) : 0.0;
            for (int i = cnt - 2; i >= 0; --i) {
                double sw = p.switch_prob[i];
                double st = 1.0 - sw;
                double ev0 = fam.evidence[p.begin + i + 1][v] * fscale[i + 1];
                double ev1 = fam.evidence[p.begin + i + 1][u] * fscale[i + 1];
                double nb0 = st * ev0 * b0[i + 1] + sw * ev1 * b1[i + 1];
                double nb1 = sw * ev0 * b0[i + 1] + st * ev1 * b1[i + 1];
                b0[i] = nb0;
                b1[i] = nb1;
            }
            for (int i = 0; i < cnt; ++i) {
                origin[p.begin + i][v] += a0[i] * b0[i];
                origin[p.begin + i][u] += a1[i] * b1[i];
            }
        }
    }
}

} // namespace

Calls resolve(const Family& fam) {
    int L = fam.loci;
    int H = fam.h;
    int K = L * H;
    int D = 2 * L;
    int N = static_cast<int>(fam.member.size());

    // Group partitions by member and split into trains of size D
    std::vector<std::vector<PulsePre>> trains[3];
    int m_pulse_cnt[3] = {0, 0, 0};
    for (int p_idx = 0; p_idx < static_cast<int>(fam.partitions.size()); ++p_idx) {
        const Partition& p = fam.partitions[p_idx];
        int who = fam.member[p.begin];
        bool is_first = (m_pulse_cnt[who] % D == 0);
        if (is_first) trains[who].emplace_back();
        trains[who].back().push_back(build_pulse_pre(fam, p_idx, is_first));
        m_pulse_cnt[who]++;
    }

    // Enumerate unordered single-locus pairs (a <= b)
    int G1 = H * (H + 1) / 2;
    std::vector<std::pair<int, int>> pair_ab(G1);
    std::vector<int> pair_idx(H * H, 0);
    {
        int idx = 0;
        for (int a = 0; a < H; ++a) {
            for (int b = a; b < H; ++b) {
                pair_ab[idx] = {a, b};
                pair_idx[a * H + b] = idx;
                pair_idx[b * H + a] = idx;
                ++idx;
            }
        }
    }

    // Total unordered member genotypes: M_tot = G1^L
    int M_tot = 1;
    for (int l = 0; l < L; ++l) M_tot *= G1;

    // Total ordered haplotype vectors (one allele per locus): H_tot = H^L
    int H_tot = 1;
    for (int l = 0; l < L; ++l) H_tot *= H;

    // Precompute prior of each ordered haplotype vector hvec in 0..H_tot-1
    std::vector<double> log_prior_h(H_tot, 0.0);
    std::vector<std::array<int, 4>> h_digits(H_tot);
    for (int hv = 0; hv < H_tot; ++hv) {
        int tmp = hv;
        double lp = 0.0;
        for (int l = 0; l < L; ++l) {
            int a = tmp % H;
            tmp /= H;
            h_digits[hv][l] = a;
            lp += std::log(fam.frequency[l * H + a]);
        }
        log_prior_h[hv] = lp;
    }

    // Precompute cols[2L] for each unordered genotype M and evaluate log L_m(M)
    std::vector<double> logL[3];
    for (int m = 0; m < 3; ++m) logL[m].assign(M_tot, 0.0);

    std::vector<std::vector<double>> dummy_gw, dummy_gc0, dummy_gc1;
    int cols[8];
    for (int M = 0; M < M_tot; ++M) {
        int tmp = M;
        for (int l = 0; l < L; ++l) {
            int pi = tmp % G1;
            tmp /= G1;
            cols[2 * l] = l * H + pair_ab[pi].first;
            cols[2 * l + 1] = l * H + pair_ab[pi].second;
        }
        for (int m = 0; m < 3; ++m) {
            double ll = 0.0;
            for (const auto& tr : trains[m]) {
                double v = eval_train(L, K, tr, cols, false, 0.0, dummy_gw, dummy_gc0, dummy_gc1);
                if (v <= kNegInf * 0.5) { ll = kNegInf; break; }
                ll += v;
            }
            logL[m][M] = ll;
        }
    }

    // Map pair of ordered haplotype vectors (hv1, hv2) -> unordered member genotype M
    // Since G1_stride[l] = G1^l, combine digit by digit
    int g_stride[4];
    g_stride[0] = 1;
    for (int l = 1; l < L; ++l) g_stride[l] = g_stride[l - 1] * G1;

    auto combine_M = [&](int hv1, int hv2) -> int {
        int M = 0;
        for (int l = 0; l < L; ++l) {
            M += pair_idx[h_digits[hv1][l] * H + h_digits[hv2][l]] * g_stride[l];
        }
        return M;
    };

    // Compute S0(g0_t) = log sum_{g0_r} exp(log_prior(g0_r) + logL[0][M(g0_t, g0_r)])
    // and S1(g1_t) = log sum_{g1_r} exp(log_prior(g1_r) + logL[1][M(g1_t, g1_r)])
    std::vector<double> logS0(H_tot, kNegInf), logS1(H_tot, kNegInf);
    for (int gt = 0; gt < H_tot; ++gt) {
        double m0 = kNegInf, m1 = kNegInf;
        for (int gr = 0; gr < H_tot; ++gr) {
            int M = combine_M(gt, gr);
            double v0 = log_prior_h[gr] + logL[0][M];
            double v1 = log_prior_h[gr] + logL[1][M];
            if (v0 > m0) m0 = v0;
            if (v1 > m1) m1 = v1;
        }
        if (m0 > kNegInf * 0.5) {
            double s0 = 0.0;
            for (int gr = 0; gr < H_tot; ++gr) {
                int M = combine_M(gt, gr);
                double v0 = log_prior_h[gr] + logL[0][M];
                if (v0 > kNegInf * 0.5) s0 += std::exp(v0 - m0);
            }
            logS0[gt] = m0 + std::log(s0);
        }
        if (m1 > kNegInf * 0.5) {
            double s1 = 0.0;
            for (int gr = 0; gr < H_tot; ++gr) {
                int M = combine_M(gt, gr);
                double v1 = log_prior_h[gr] + logL[1][M];
                if (v1 > kNegInf * 0.5) s1 += std::exp(v1 - m1);
            }
            logS1[gt] = m1 + std::log(s1);
        }
    }

    // Joint over (g0_t, g1_t)
    double max_joint = kNegInf;
    for (int g0t = 0; g0t < H_tot; ++g0t) {
        if (logS0[g0t] <= kNegInf * 0.5) continue;
        double base0 = log_prior_h[g0t] + logS0[g0t];
        for (int g1t = 0; g1t < H_tot; ++g1t) {
            if (logS1[g1t] <= kNegInf * 0.5) continue;
            double v = base0 + log_prior_h[g1t] + logS1[g1t];
            if (v > max_joint) max_joint = v;
        }
    }

    Calls result;
    result.origin.assign(N, Row(K, 0.0));
    result.copies.assign(4, Row(K, 0.0));

    // Guard against impossible stress probe (zero total likelihood)
    if (max_joint <= kNegInf * 0.5) {
        for (int r = 0; r < 4; ++r) result.copies[r] = fam.frequency;
        // Fill valid origin respecting locked links
        for (int m = 0; m < 3; ++m) {
            for (const auto& tr : trains[m]) {
                for (const auto& pp : tr) {
                    const Partition& p = *pp.part;
                    Row avg(K, 0.0);
                    for (int i = 0; i < p.count; ++i) {
                        for (int c = 0; c < K; ++c) avg[c] += fam.evidence[p.begin + i][c];
                    }
                    double s = std::accumulate(avg.begin(), avg.end(), 0.0);
                    if (s > 0.0) for (double& x : avg) x /= s;
                    else avg.assign(K, 1.0 / K);
                    for (int i = 0; i < p.count; ++i) result.origin[p.begin + i] = avg;
                }
            }
        }
        return result;
    }

    // Compute normalized posteriors:
    // P(g0_t | data), P(g1_t | data), and W_2(M2)
    std::vector<double> p_g0t(H_tot, 0.0), p_g1t(H_tot, 0.0);
    std::vector<double> W[3];
    for (int m = 0; m < 3; ++m) W[m].assign(M_tot, 0.0);

    double Z_joint = 0.0;
    for (int g0t = 0; g0t < H_tot; ++g0t) {
        if (logS0[g0t] <= kNegInf * 0.5) continue;
        double base0 = log_prior_h[g0t] + logS0[g0t] - max_joint;
        for (int g1t = 0; g1t < H_tot; ++g1t) {
            if (logS1[g1t] <= kNegInf * 0.5) continue;
            int M2 = combine_M(g0t, g1t);
            double w = std::exp(base0 + log_prior_h[g1t] + logS1[g1t]);
            Z_joint += w;
            p_g0t[g0t] += w;
            p_g1t[g1t] += w;
            W[2][M2] += w;
        }
    }
    double inv_Z = 1.0 / Z_joint;
    for (double& x : p_g0t) x *= inv_Z;
    for (double& x : p_g1t) x *= inv_Z;
    // Independent child posterior ignoring parents
    {
        W[2].assign(M_tot, 0.0);
        double m2_max = kNegInf;
        for (int g0t = 0; g0t < H_tot; ++g0t)
            for (int g1t = 0; g1t < H_tot; ++g1t) {
                int M2 = combine_M(g0t, g1t);
                if (logL[2][M2] <= kNegInf * 0.5) continue;
                double v = log_prior_h[g0t] + log_prior_h[g1t] + logL[2][M2];
                if (v > m2_max) m2_max = v;
            }
        double z2 = 0.0;
        for (int g0t = 0; g0t < H_tot; ++g0t)
            for (int g1t = 0; g1t < H_tot; ++g1t) {
                int M2 = combine_M(g0t, g1t);
                if (logL[2][M2] <= kNegInf * 0.5) continue;
                double w = std::exp(log_prior_h[g0t] + log_prior_h[g1t] + logL[2][M2] - m2_max);
                W[2][M2] += w; z2 += w;
            }
        if (z2 > 0.0) for (double& x : W[2]) x /= z2;
    }

    // Marginalize copies[0], copies[2] and compute W[0], W[1], copies[1], copies[3]
    for (int gt = 0; gt < H_tot; ++gt) {
        double w0 = p_g0t[gt];
        if (w0 > 0.0) {
            for (int l = 0; l < L; ++l) result.copies[0][l * H + h_digits[gt][l]] += w0;
            for (int gr = 0; gr < H_tot; ++gr) {
                int M0 = combine_M(gt, gr);
                if (logL[0][M0] <= kNegInf * 0.5) continue;
                double cond = std::exp(log_prior_h[gr] + logL[0][M0] - logS0[gt]);
                double w = w0 * cond;
                W[0][M0] += w;
                for (int l = 0; l < L; ++l) result.copies[1][l * H + h_digits[gr][l]] += w;
            }
        }
        double w1 = p_g1t[gt];
        if (w1 > 0.0) {
            for (int l = 0; l < L; ++l) result.copies[2][l * H + h_digits[gt][l]] += w1;
            for (int gr = 0; gr < H_tot; ++gr) {
                int M1 = combine_M(gt, gr);
                if (logL[1][M1] <= kNegInf * 0.5) continue;
                double cond = std::exp(log_prior_h[gr] + logL[1][M1] - logS1[gt]);
                double w = w1 * cond;
                W[1][M1] += w;
                for (int l = 0; l < L; ++l) result.copies[3][l * H + h_digits[gr][l]] += w;
            }
        }
    }

    // Backward pass per member over non-negligible genotypes M
    for (int m = 0; m < 3; ++m) {
        for (const auto& tr : trains[m]) {
            int T = static_cast<int>(tr.size());
            std::vector<std::vector<double>> gw(T, std::vector<double>(K, 0.0));
            std::vector<std::vector<double>> gc0(T, std::vector<double>(K * K, 0.0));
            std::vector<std::vector<double>> gc1(T, std::vector<double>(K * K, 0.0));
            for (int M = 0; M < M_tot; ++M) {
                if (W[m][M] <= 1e-18) continue;
                int tmp = M;
                for (int l = 0; l < L; ++l) {
                    int pi = tmp % G1;
                    tmp /= G1;
                    cols[2 * l] = l * H + pair_ab[pi].first;
                    cols[2 * l + 1] = l * H + pair_ab[pi].second;
                }
                eval_train(L, K, tr, cols, true, W[m][M], gw, gc0, gc1);
            }
            for (int t = 0; t < T; ++t) {
                emit_pulse_origin(fam, tr[t], gw[t], gc0[t], gc1[t], result.origin);
            }
        }
    }

    // Final normalization guard (preserves exact probabilities while cleaning tiny fp drift)
    for (int i = 0; i < N; ++i) {
        double s = 0.0;
        for (int c = 0; c < K; ++c) {
            if (result.origin[i][c] < 0.0) result.origin[i][c] = 0.0;
            s += result.origin[i][c];
        }
        if (s > 0.0) {
            for (int c = 0; c < K; ++c) result.origin[i][c] /= s;
        }
    }
    for (int r = 0; r < 4; ++r) {
        for (int l = 0; l < L; ++l) {
            double s = 0.0;
            for (int h = 0; h < H; ++h) {
                if (result.copies[r][l * H + h] < 0.0) result.copies[r][l * H + h] = 0.0;
                s += result.copies[r][l * H + h];
            }
            if (s > 0.0) {
                for (int h = 0; h < H; ++h) result.copies[r][l * H + h] /= s;
            }
        }
    }

    return result;
}

} // namespace panel
