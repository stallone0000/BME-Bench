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
    int p_idx, begin, count;
    bool is_first;
    double collision, log_scale;
    std::vector<double> wash, carry0, carry1;
    const Partition* part;
};

PulsePre build_pulse_pre(const Family& fam, int p_idx, bool is_first) {
    const Partition& p = fam.partitions[p_idx];
    int K = fam.loci * fam.h;
    PulsePre pre{p_idx, p.begin, p.count, is_first, is_first ? 0.0 : p.collision, 0.0,
                 std::vector<double>(K, 0.0), std::vector<double>(K * K, 0.0), std::vector<double>(K * K, 0.0), &p};
    std::vector<double> fscale(p.count, 1.0);
    for (int i = 0; i < p.count; ++i) {
        double mx = 0.0;
        for (int c = 0; c < K; ++c) mx = std::max(mx, fam.evidence[p.begin + i][c]);
        if (mx <= 1e-300) mx = 1.0;
        fscale[i] = 1.0 / mx;
        pre.log_scale += std::log(mx);
    }
    double wf = is_first ? 1.0 : (1.0 - p.collision);
    for (int u = 0; u < K; ++u) {
        double prod = wf;
        for (int i = 0; i < p.count; ++i) prod *= fam.evidence[p.begin + i][u] * fscale[i];
        pre.wash[u] = prod;
    }
    if (!is_first && p.collision > 0.0) {
        for (int v = 0; v < K; ++v) {
            for (int u = 0; u < K; ++u) {
                double a0 = fam.evidence[p.begin][v] * fscale[0], a1 = 0.0;
                for (int i = 0; i + 1 < p.count; ++i) {
                    double sw = p.switch_prob[i], st = 1.0 - sw;
                    double n0 = (a0 * st + a1 * sw) * (fam.evidence[p.begin + i + 1][v] * fscale[i + 1]);
                    double n1 = (a0 * sw + a1 * st) * (fam.evidence[p.begin + i + 1][u] * fscale[i + 1]);
                    a0 = n0; a1 = n1;
                }
                pre.carry0[v * K + u] = p.collision * a0;
                pre.carry1[v * K + u] = p.collision * a1;
            }
        }
    }
    return pre;
}

// Strong competent mean-field / sequential-expected-depletion baseline:
// Uses full exact extend(), full exact Mendelian coupling, full exact 2-state carryover HMM,
// but approximates reservoir depletion via sequential expected remaining copy counts (mean-field)
// instead of exact 2^(2L) subset-state DP.
double eval_train_mf(int L, int K, const std::vector<PulsePre>& train, const int* cols,
                     bool do_backward, double post_weight,
                     std::vector<std::vector<double>>& gw,
                     std::vector<std::vector<double>>& gc0,
                     std::vector<std::vector<double>>& gc1) {
    int T = static_cast<int>(train.size());
    if (T == 0) return 0.0;
    int D = 2 * L;
    int ucols[8], U = 0, col_to_u[18];
    double init_cnt[8] = {};
    for (int i = 0; i < D; ++i) {
        int c = cols[i];
        int found = -1;
        for (int u = 0; u < U; ++u) if (ucols[u] == c) { found = u; break; }
        if (found < 0) { col_to_u[c] = U; ucols[U] = c; init_cnt[U] = 1.0; ++U; }
        else init_cnt[found] += 1.0;
    }

    // Sequential mean-field remaining counts rem[t][u] updated by local filtered draw posteriors
    std::vector<std::array<double, 8>> rem(T + 1);
    for (int u = 0; u < U; ++u) rem[0][u] = init_cnt[u];

    std::vector<std::array<double, 8>> alpha(T + 1);
    std::vector<double> lscale(T, 1.0);
    std::vector<std::array<double, 8>> draw_p(T);
    double log_ll = 0.0;

    for (int t = 0; t < T; ++t) {
        const PulsePre& pp = train[t];
        const Row& cap = pp.part->capture;
        log_ll += pp.log_scale;

        double Z = 0.0;
        for (int u = 0; u < U; ++u) {
            double r = std::max(1e-6, rem[t][u]);
            Z += r * cap[ucols[u]];
        }
        for (int u = 0; u < U; ++u) {
            draw_p[t][u] = (std::max(1e-6, rem[t][u]) * cap[ucols[u]]) / Z;
        }

        alpha[t + 1].fill(0.0);
        double draw_post[8] = {};
        double max_v = 0.0;
        if (t == 0) {
            for (int u = 0; u < U; ++u) {
                double v = draw_p[0][u] * pp.wash[ucols[u]];
                alpha[1][u] = v;
                draw_post[u] = v;
                if (v > max_v) max_v = v;
            }
        } else {
            for (int vu = 0; vu < U; ++vu) {
                double a = alpha[t][vu];
                if (a <= 0.0) continue;
                int vc = ucols[vu];
                for (int uu = 0; uu < U; ++uu) {
                    int uc = ucols[uu];
                    double base = a * draw_p[t][uu];
                    double to_u = base * (pp.wash[uc] + pp.carry1[vc * K + uc]);
                    double to_v = base * pp.carry0[vc * K + uc];
                    alpha[t + 1][uu] += to_u;
                    alpha[t + 1][vu] += to_v;
                    draw_post[uu] += to_u + to_v;
                    if (alpha[t + 1][uu] > max_v) max_v = alpha[t + 1][uu];
                    if (alpha[t + 1][vu] > max_v) max_v = alpha[t + 1][vu];
                }
            }
        }
        if (max_v <= 0.0) return kNegInf;
        double inv_m = 1.0 / max_v;
        lscale[t] = inv_m;
        log_ll += std::log(max_v);
        double dp_sum = 0.0;
        for (int u = 0; u < U; ++u) {
            alpha[t + 1][u] *= inv_m;
            dp_sum += draw_post[u];
        }
        for (int u = 0; u < U; ++u) {
            double used_u = (dp_sum > 0.0) ? (draw_post[u] / dp_sum) : (1.0 / U);
            rem[t + 1][u] = std::max(0.0, rem[t][u] - used_u);
        }
    }

    double sum_end = 0.0;
    for (int u = 0; u < U; ++u) sum_end += alpha[T][u];
    if (sum_end <= 0.0) return kNegInf;
    log_ll += std::log(sum_end);
    if (!do_backward || post_weight <= 0.0) return log_ll;

    std::array<double, 8> beta{}, bprev{};
    double inv_sum = post_weight / sum_end;
    for (int u = 0; u < U; ++u) beta[u] = inv_sum;

    for (int t = T - 1; t >= 1; --t) {
        const PulsePre& pp = train[t];
        double sc = lscale[t];
        bprev.fill(0.0);
        for (int vu = 0; vu < U; ++vu) {
            int vc = ucols[vu];
            double a = alpha[t][vu];
            for (int uu = 0; uu < U; ++uu) {
                int uc = ucols[uu];
                double dp = draw_p[t][uu] * sc;
                double w_u = pp.wash[uc];
                double c0 = pp.carry0[vc * K + uc];
                double c1 = pp.carry1[vc * K + uc];
                bprev[vu] += dp * ((w_u + c1) * beta[uu] + c0 * beta[vu]);
                if (a > 0.0) {
                    double base = a * dp;
                    gw[t][uc] += base * w_u * beta[uu];
                    gc0[t][vc * K + uc] += base * c0 * beta[vu];
                    gc1[t][vc * K + uc] += base * c1 * beta[uu];
                }
            }
        }
        beta = bprev;
    }
    for (int u = 0; u < U; ++u) {
        int uc = ucols[u];
        gw[0][uc] += draw_p[0][u] * lscale[0] * train[0].wash[uc] * beta[u];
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
    for (int u = 0; u < K; ++u) {
        if (gw[u] <= 0.0) continue;
        for (int i = 0; i < cnt; ++i) origin[p.begin + i][u] += gw[u];
    }
    if (pp.is_first || p.collision <= 0.0) return;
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
            double w0 = gc0[v * K + u], w1 = gc1[v * K + u];
            if (w0 <= 0.0 && w1 <= 0.0) continue;
            a0[0] = fam.evidence[p.begin][v] * fscale[0]; a1[0] = 0.0;
            for (int i = 0; i + 1 < cnt; ++i) {
                double sw = p.switch_prob[i], st = 1.0 - sw;
                a0[i + 1] = (a0[i] * st + a1[i] * sw) * (fam.evidence[p.begin + i + 1][v] * fscale[i + 1]);
                a1[i + 1] = (a0[i] * sw + a1[i] * st) * (fam.evidence[p.begin + i + 1][u] * fscale[i + 1]);
            }
            b0[cnt - 1] = (a0[cnt - 1] > 0.0) ? (w0 / a0[cnt - 1]) : 0.0;
            b1[cnt - 1] = (a1[cnt - 1] > 0.0) ? (w1 / a1[cnt - 1]) : 0.0;
            for (int i = cnt - 2; i >= 0; --i) {
                double sw = p.switch_prob[i], st = 1.0 - sw;
                double ev0 = fam.evidence[p.begin + i + 1][v] * fscale[i + 1];
                double ev1 = fam.evidence[p.begin + i + 1][u] * fscale[i + 1];
                b0[i] = st * ev0 * b0[i + 1] + sw * ev1 * b1[i + 1];
                b1[i] = sw * ev0 * b0[i + 1] + st * ev1 * b1[i + 1];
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
    int L = fam.loci, H = fam.h, K = L * H, D = 2 * L;
    int N = static_cast<int>(fam.member.size());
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

    int G1 = H * (H + 1) / 2;
    std::vector<std::pair<int, int>> pair_ab(G1);
    std::vector<int> pair_idx(H * H, 0);
    for (int a = 0, idx = 0; a < H; ++a)
        for (int b = a; b < H; ++b, ++idx) { pair_ab[idx] = {a, b}; pair_idx[a * H + b] = pair_idx[b * H + a] = idx; }

    int M_tot = 1, H_tot = 1;
    for (int l = 0; l < L; ++l) { M_tot *= G1; H_tot *= H; }
    std::vector<double> log_prior_h(H_tot, 0.0);
    std::vector<std::array<int, 4>> h_digits(H_tot);
    for (int hv = 0; hv < H_tot; ++hv) {
        int tmp = hv; double lp = 0.0;
        for (int l = 0; l < L; ++l) { int a = tmp % H; tmp /= H; h_digits[hv][l] = a; lp += std::log(fam.frequency[l * H + a]); }
        log_prior_h[hv] = lp;
    }

    std::vector<double> logL[3];
    for (int m = 0; m < 3; ++m) logL[m].assign(M_tot, 0.0);
    std::vector<std::vector<double>> dgw, dgc0, dgc1;
    int cols[8];
    for (int M = 0; M < M_tot; ++M) {
        int tmp = M;
        for (int l = 0; l < L; ++l) { int pi = tmp % G1; tmp /= G1; cols[2 * l] = l * H + pair_ab[pi].first; cols[2 * l + 1] = l * H + pair_ab[pi].second; }
        for (int m = 0; m < 3; ++m) {
            double ll = 0.0;
            for (const auto& tr : trains[m]) {
                double v = eval_train_mf(L, K, tr, cols, false, 0.0, dgw, dgc0, dgc1);
                if (v <= kNegInf * 0.5) { ll = kNegInf; break; }
                ll += v;
            }
            logL[m][M] = ll;
        }
    }

    int g_stride[4]; g_stride[0] = 1;
    for (int l = 1; l < L; ++l) g_stride[l] = g_stride[l - 1] * G1;
    auto combine_M = [&](int hv1, int hv2) {
        int M = 0;
        for (int l = 0; l < L; ++l) M += pair_idx[h_digits[hv1][l] * H + h_digits[hv2][l]] * g_stride[l];
        return M;
    };

    std::vector<double> logS0(H_tot, kNegInf), logS1(H_tot, kNegInf);
    for (int gt = 0; gt < H_tot; ++gt) {
        double m0 = kNegInf, m1 = kNegInf;
        for (int gr = 0; gr < H_tot; ++gr) {
            int M = combine_M(gt, gr);
            m0 = std::max(m0, log_prior_h[gr] + logL[0][M]);
            m1 = std::max(m1, log_prior_h[gr] + logL[1][M]);
        }
        if (m0 > kNegInf * 0.5) {
            double s0 = 0.0;
            for (int gr = 0; gr < H_tot; ++gr) { double v = log_prior_h[gr] + logL[0][combine_M(gt, gr)]; if (v > kNegInf * 0.5) s0 += std::exp(v - m0); }
            logS0[gt] = m0 + std::log(s0);
        }
        if (m1 > kNegInf * 0.5) {
            double s1 = 0.0;
            for (int gr = 0; gr < H_tot; ++gr) { double v = log_prior_h[gr] + logL[1][combine_M(gt, gr)]; if (v > kNegInf * 0.5) s1 += std::exp(v - m1); }
            logS1[gt] = m1 + std::log(s1);
        }
    }

    double max_joint = kNegInf;
    for (int g0t = 0; g0t < H_tot; ++g0t) {
        if (logS0[g0t] <= kNegInf * 0.5) continue;
        double b0 = log_prior_h[g0t] + logS0[g0t];
        for (int g1t = 0; g1t < H_tot; ++g1t) {
            if (logS1[g1t] <= kNegInf * 0.5) continue;
            int M2 = combine_M(g0t, g1t);
            if (logL[2][M2] <= kNegInf * 0.5) continue;
            max_joint = std::max(max_joint, b0 + log_prior_h[g1t] + logS1[g1t] + logL[2][M2]);
        }
    }

    Calls result;
    result.origin.assign(N, Row(K, 0.0));
    result.copies.assign(4, Row(K, 0.0));
    if (max_joint <= kNegInf * 0.5) {
        for (int r = 0; r < 4; ++r) result.copies[r] = fam.frequency;
        for (int i = 0; i < N; ++i) result.origin[i].assign(K, 1.0 / K);
        return result;
    }

    std::vector<double> p_g0t(H_tot, 0.0), p_g1t(H_tot, 0.0);
    std::vector<double> W[3];
    for (int m = 0; m < 3; ++m) W[m].assign(M_tot, 0.0);
    double Z_j = 0.0;
    for (int g0t = 0; g0t < H_tot; ++g0t) {
        if (logS0[g0t] <= kNegInf * 0.5) continue;
        double b0 = log_prior_h[g0t] + logS0[g0t] - max_joint;
        for (int g1t = 0; g1t < H_tot; ++g1t) {
            if (logS1[g1t] <= kNegInf * 0.5) continue;
            int M2 = combine_M(g0t, g1t);
            if (logL[2][M2] <= kNegInf * 0.5) continue;
            double w = std::exp(b0 + log_prior_h[g1t] + logS1[g1t] + logL[2][M2]);
            Z_j += w; p_g0t[g0t] += w; p_g1t[g1t] += w; W[2][M2] += w;
        }
    }
    double inv_Z = 1.0 / Z_j;
    for (double& x : p_g0t) x *= inv_Z;
    for (double& x : p_g1t) x *= inv_Z;
    for (double& x : W[2]) x *= inv_Z;

    for (int gt = 0; gt < H_tot; ++gt) {
        if (p_g0t[gt] > 0.0) {
            for (int l = 0; l < L; ++l) result.copies[0][l * H + h_digits[gt][l]] += p_g0t[gt];
            for (int gr = 0; gr < H_tot; ++gr) {
                int M0 = combine_M(gt, gr);
                if (logL[0][M0] <= kNegInf * 0.5) continue;
                double w = p_g0t[gt] * std::exp(log_prior_h[gr] + logL[0][M0] - logS0[gt]);
                W[0][M0] += w;
                for (int l = 0; l < L; ++l) result.copies[1][l * H + h_digits[gr][l]] += w;
            }
        }
        if (p_g1t[gt] > 0.0) {
            for (int l = 0; l < L; ++l) result.copies[2][l * H + h_digits[gt][l]] += p_g1t[gt];
            for (int gr = 0; gr < H_tot; ++gr) {
                int M1 = combine_M(gt, gr);
                if (logL[1][M1] <= kNegInf * 0.5) continue;
                double w = p_g1t[gt] * std::exp(log_prior_h[gr] + logL[1][M1] - logS1[gt]);
                W[1][M1] += w;
                for (int l = 0; l < L; ++l) result.copies[3][l * H + h_digits[gr][l]] += w;
            }
        }
    }

    for (int m = 0; m < 3; ++m) {
        for (const auto& tr : trains[m]) {
            int T = static_cast<int>(tr.size());
            std::vector<std::vector<double>> gw(T, std::vector<double>(K, 0.0));
            std::vector<std::vector<double>> gc0(T, std::vector<double>(K * K, 0.0));
            std::vector<std::vector<double>> gc1(T, std::vector<double>(K * K, 0.0));
            for (int M = 0; M < M_tot; ++M) {
                if (W[m][M] <= 1e-18) continue;
                int tmp = M;
                for (int l = 0; l < L; ++l) { int pi = tmp % G1; tmp /= G1; cols[2 * l] = l * H + pair_ab[pi].first; cols[2 * l + 1] = l * H + pair_ab[pi].second; }
                eval_train_mf(L, K, tr, cols, true, W[m][M], gw, gc0, gc1);
            }
            for (int t = 0; t < T; ++t) emit_pulse_origin(fam, tr[t], gw[t], gc0[t], gc1[t], result.origin);
        }
    }

    for (int i = 0; i < N; ++i) {
        double s = 0.0; for (double& x : result.origin[i]) { if (x < 0.0) x = 0.0; s += x; }
        if (s > 0.0) for (double& x : result.origin[i]) x /= s;
    }
    for (int r = 0; r < 4; ++r)
        for (int l = 0; l < L; ++l) {
            double s = 0.0; for (int h = 0; h < H; ++h) { if (result.copies[r][l * H + h] < 0.0) result.copies[r][l * H + h] = 0.0; s += result.copies[r][l * H + h]; }
            if (s > 0.0) for (int h = 0; h < H; ++h) result.copies[r][l * H + h] /= s;
        }
    return result;
}
} // namespace panel
