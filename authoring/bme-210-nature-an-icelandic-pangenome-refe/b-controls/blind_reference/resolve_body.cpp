#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace panel {
namespace {

constexpr double kNegInf = -1e300;
constexpr double kTiny = 1e-300;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next_u64() {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return x * 2685821657736338717ULL;
    }
    double next_unit() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    int next_int(int n) {
        return static_cast<int>(next_u64() % static_cast<uint64_t>(n));
    }
};

struct LocusState {
    int t0 = 0, u0 = 0, t1 = 0, u1 = 0;
};

inline double frag_locus_ev(const Row& ev, int l, int H, int member, const LocusState& st) {
    int base = l * H;
    if (member == 0) return ev[base + st.t0] + ev[base + st.u0];
    if (member == 1) return ev[base + st.t1] + ev[base + st.u1];
    return ev[base + st.t0] + ev[base + st.t1];
}

int sample_from_probs(const double* p, int n, Rng& rng) {
    double u = rng.next_unit();
    double c = 0.0;
    for (int i = 0; i < n - 1; ++i) {
        c += p[i];
        if (u < c) return i;
    }
    return n - 1;
}

double softmax_in_place(double* vals, int n) {
    double mx = vals[0];
    for (int i = 1; i < n; ++i) if (vals[i] > mx) mx = vals[i];
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        vals[i] = std::exp(vals[i] - mx);
        sum += vals[i];
    }
    double inv = 1.0 / sum;
    for (int i = 0; i < n; ++i) vals[i] *= inv;
    return mx + std::log(sum);
}

// Compute exact log-likelihood of a family state.
double total_log_post(
    const Family& fam,
    const std::vector<double>& logf,
    const std::vector<LocusState>& st
) {
    const int L = fam.loci;
    const int H = fam.h;
    const int N = static_cast<int>(fam.member.size());
    double lp = 0.0;
    for (int l = 0; l < L; ++l) {
        int b = l * H;
        lp += logf[b + st[l].t0] + logf[b + st[l].u0] + logf[b + st[l].t1] + logf[b + st[l].u1];
    }
    for (int i = 0; i < N; ++i) {
        double s = 0.0;
        const auto& ev = fam.evidence[i];
        int m = fam.member[i];
        for (int l = 0; l < L; ++l) s += frag_locus_ev(ev, l, H, m, st[l]);
        lp += std::log(std::max(kTiny, s));
    }
    return lp;
}

// Exact enumeration for small state spaces (e.g., L=2, H=2 => 16^2 = 256; L=2, H=3 => 81^2 = 6561)
// Note: even better, with (t0, u0, t1, u1) factorization on the LAST locus, we only enumerate
// outer loci in H^(4*(L-1)) and analytically marginalize the last locus!
// For L=2, H<=6: outer locus has H^4 <= 1296 states, and inner locus is O(N*H^2) EXACT!!
// WAIT A SECOND! For L=2, ANY H <= 6 is 100% EXACT in 1296 * O(N*H^2)? Let's check: 1296 * 300 * 21 ~ 8M ops,
// maybe ~25ms per family -> 450 * 25ms = 11s if H=6. For L=2, H<=4 (256 outer states), it's <2ms per family!
bool try_exact_L2(const Family& fam, const std::vector<double>& logf, Calls& calls) {
    const int L = fam.loci;
    const int H = fam.h;
    if (L != 2 || H > 3) return false;
    const int N = static_cast<int>(fam.member.size());
    const int K = L * H;

    // Partition fragments by member
    std::array<std::vector<int>, 3> by_m;
    for (int i = 0; i < N; ++i) by_m[fam.member[i]].push_back(i);

    int H2 = H * H;
    int H4 = H2 * H2;
    std::vector<double> outer_logz(H4, kNegInf);
    // Store per outer state g0: exact conditional marginals for locus 1 and origin contributions
    // To keep memory tiny, do 2 passes (or accumulate in log-space / weighted after finding max logZ).
    std::vector<double> S_buf(N);
    double LL0[4][4], LL1[4][4], LL2[4][4];
    double A[4][4], B[4][4], Z0[4], Z1[4], P01[16];

    auto eval_g0 = [&](int t0, int u0, int t1, int u1, bool accum, double w_outer,
                       Matrix& copies, Matrix& origin) -> double {
        LocusState s0{t0, u0, t1, u1};
        double lp0 = logf[t0] + logf[u0] + logf[t1] + logf[u1];
        for (int i = 0; i < N; ++i) {
            S_buf[i] = frag_locus_ev(fam.evidence[i], 0, H, fam.member[i], s0);
        }
        // Compute LL0, LL1, LL2 for locus 1
        for (int a = 0; a < H; ++a) {
            for (int b = a; b < H; ++b) {
                double s_0 = 0.0, s_1 = 0.0, s_2 = 0.0;
                for (int i : by_m[0]) s_0 += std::log(std::max(kTiny, S_buf[i] + fam.evidence[i][H + a] + fam.evidence[i][H + b]));
                for (int i : by_m[1]) s_1 += std::log(std::max(kTiny, S_buf[i] + fam.evidence[i][H + a] + fam.evidence[i][H + b]));
                for (int i : by_m[2]) s_2 += std::log(std::max(kTiny, S_buf[i] + fam.evidence[i][H + a] + fam.evidence[i][H + b]));
                LL0[a][b] = LL0[b][a] = s_0;
                LL1[a][b] = LL1[b][a] = s_1;
                LL2[a][b] = LL2[b][a] = s_2;
            }
        }
        for (int a = 0; a < H; ++a) {
            double mxA = kNegInf, mxB = kNegInf;
            for (int b = 0; b < H; ++b) {
                A[a][b] = logf[H + a] + logf[H + b] + LL0[a][b];
                B[a][b] = logf[H + a] + logf[H + b] + LL1[a][b];
                if (A[a][b] > mxA) mxA = A[a][b];
                if (B[a][b] > mxB) mxB = B[a][b];
            }
            double sA = 0.0, sB = 0.0;
            for (int b = 0; b < H; ++b) {
                sA += std::exp(A[a][b] - mxA);
                sB += std::exp(B[a][b] - mxB);
            }
            Z0[a] = mxA + std::log(sA);
            Z1[a] = mxB + std::log(sB);
        }
        for (int a = 0; a < H; ++a) {
            for (int b = 0; b < H; ++b) {
                P01[a * H + b] = Z0[a] + Z1[b] + LL2[a][b];
            }
        }
        double logz1 = softmax_in_place(P01, H2);
        if (!accum) return lp0 + logz1;

        // Locus 0 copies
        copies[0][t0] += w_outer;
        copies[1][u0] += w_outer;
        copies[2][t1] += w_outer;
        copies[3][u1] += w_outer;

        // Locus 1 exact conditional marginals
        double pt0[4] = {}, pt1[4] = {};
        for (int a = 0; a < H; ++a) {
            for (int b = 0; b < H; ++b) {
                double p = P01[a * H + b];
                pt0[a] += p;
                pt1[b] += p;
            }
        }
        double p0_pair[4][4] = {}, p1_pair[4][4] = {};
        for (int a = 0; a < H; ++a) {
            copies[0][H + a] += w_outer * pt0[a];
            copies[2][H + a] += w_outer * pt1[a];
            for (int b = 0; b < H; ++b) {
                double pu0 = pt0[a] * std::exp(A[a][b] - Z0[a]);
                double pu1 = pt1[a] * std::exp(B[a][b] - Z1[a]);
                copies[1][H + b] += w_outer * pu0;
                copies[3][H + b] += w_outer * pu1;
                p0_pair[a][b] = pu0;
                p1_pair[a][b] = pu1;
            }
        }

        // Exact origin probabilities
        for (int i : by_m[0]) {
            const auto& ev = fam.evidence[i];
            double s0v = S_buf[i];
            for (int a = 0; a < H; ++a) {
                for (int b = 0; b < H; ++b) {
                    double w = w_outer * p0_pair[a][b];
                    if (w <= 1e-18) continue;
                    double denom = s0v + ev[H + a] + ev[H + b];
                    if (denom <= kTiny) continue;
                    double inv = w / denom;
                    origin[i][t0] += inv * ev[t0];
                    origin[i][u0] += inv * ev[u0];
                    origin[i][H + a] += inv * ev[H + a];
                    origin[i][H + b] += inv * ev[H + b];
                }
            }
        }
        for (int i : by_m[1]) {
            const auto& ev = fam.evidence[i];
            double s0v = S_buf[i];
            for (int a = 0; a < H; ++a) {
                for (int b = 0; b < H; ++b) {
                    double w = w_outer * p1_pair[a][b];
                    if (w <= 1e-18) continue;
                    double denom = s0v + ev[H + a] + ev[H + b];
                    if (denom <= kTiny) continue;
                    double inv = w / denom;
                    origin[i][t1] += inv * ev[t1];
                    origin[i][u1] += inv * ev[u1];
                    origin[i][H + a] += inv * ev[H + a];
                    origin[i][H + b] += inv * ev[H + b];
                }
            }
        }
        for (int i : by_m[2]) {
            const auto& ev = fam.evidence[i];
            double s0v = S_buf[i];
            for (int a = 0; a < H; ++a) {
                for (int b = 0; b < H; ++b) {
                    double w = w_outer * P01[a * H + b];
                    if (w <= 1e-18) continue;
                    double denom = s0v + ev[H + a] + ev[H + b];
                    if (denom <= kTiny) continue;
                    double inv = w / denom;
                    origin[i][t0] += inv * ev[t0];
                    origin[i][t1] += inv * ev[t1];
                    origin[i][H + a] += inv * ev[H + a];
                    origin[i][H + b] += inv * ev[H + b];
                }
            }
        }
        return lp0 + logz1;
    };

    Matrix dummy;
    int idx = 0;
    for (int t0 = 0; t0 < H; ++t0)
      for (int u0 = 0; u0 < H; ++u0)
        for (int t1 = 0; t1 < H; ++t1)
          for (int u1 = 0; u1 < H; ++u1)
            outer_logz[idx++] = eval_g0(t0, u0, t1, u1, false, 0.0, dummy, dummy);

    softmax_in_place(outer_logz.data(), H4);
    calls.origin.assign(N, Row(K, 0.0));
    calls.copies.assign(4, Row(K, 0.0));

    idx = 0;
    for (int t0 = 0; t0 < H; ++t0)
      for (int u0 = 0; u0 < H; ++u0)
        for (int t1 = 0; t1 < H; ++t1)
          for (int u1 = 0; u1 < H; ++u1) {
              double w = outer_logz[idx++];
              if (w > 1e-14) {
                  eval_g0(t0, u0, t1, u1, true, w, calls.copies, calls.origin);
              }
          }
    return true;
}

} // namespace

Calls resolve(const Family& fam) {
    const int L = fam.loci;
    const int H = fam.h;
    const int K = L * H;
    const int N = static_cast<int>(fam.member.size());

    std::vector<double> logf(K);
    for (int j = 0; j < K; ++j) logf[j] = std::log(std::max(1e-15, fam.frequency[j]));

    Calls calls;
    if (try_exact_L2(fam, logf, calls)) {
        // Renormalize tiny floating drift
        for (int i = 0; i < N; ++i) {
            double s = std::accumulate(calls.origin[i].begin(), calls.origin[i].end(), 0.0);
            if (s > 0.0) for (double& x : calls.origin[i]) x /= s;
            else calls.origin[i] = fam.evidence[i];
        }
        for (int r = 0; r < 4; ++r) {
            for (int l = 0; l < L; ++l) {
                double s = 0.0;
                for (int h = 0; h < H; ++h) s += calls.copies[r][l * H + h];
                if (s > 0.0) for (int h = 0; h < H; ++h) calls.copies[r][l * H + h] /= s;
            }
        }
        return calls;
    }

    // General Rao-Blackwellized Multi-Chain Locus-Block Gibbs + Parallel/Swap Moves
    // Deterministic seed derived solely from input family
    uint64_t seed = 0x517cc1b727220a95ULL ^ (static_cast<uint64_t>(L) << 32) ^ (static_cast<uint64_t>(H) << 16) ^ static_cast<uint64_t>(N);
    for (int j = 0; j < K; ++j) {
        uint64_t bits = 0;
        double v = fam.frequency[j];
        std::copy(reinterpret_cast<const char*>(&v), reinterpret_cast<const char*>(&v) + 8, reinterpret_cast<char*>(&bits));
        seed ^= bits + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
    }
    Rng rng(seed);

    // Precompute active fragments per locus and member (skip fragments with ~0 evidence at locus l)
    std::vector<std::array<std::vector<int>, 3>> active(L);
    for (int i = 0; i < N; ++i) {
        int m = fam.member[i];
        for (int l = 0; l < L; ++l) {
            double mx = 0.0;
            for (int h = 0; h < H; ++h) mx = std::max(mx, fam.evidence[i][l * H + h]);
            if (mx > 1e-15) active[l][m].push_back(i);
        }
    }

    // Parallel tempering with 2 temperatures per restart, 2 independent restarts
    constexpr int kRestarts = 2;
    constexpr int kTemps = 2;
    const double betas[kTemps] = {1.0, 0.35};
    const int burn_in = 20;
    const int samples = 70;

    calls.origin.assign(N, Row(K, 0.0));
    calls.copies.assign(4, Row(K, 0.0));
    double total_samples = 0.0;

    double LL0[6][6], LL1[6][6], LL2[6][6];
    double A[6][6], B[6][6], Z0[6], Z1[6], P01[36], Uprobs[6];

    for (int rs = 0; rs < kRestarts; ++rs) {
        std::array<std::vector<LocusState>, kTemps> chains;
        std::array<std::vector<double>, kTemps> frag_sum;
        for (int t = 0; t < kTemps; ++t) {
            chains[t].resize(L);
            for (int l = 0; l < L; ++l) {
                auto draw_h = [&]() {
                    return sample_from_probs(fam.frequency.data() + l * H, H, rng);
                };
                if (rs == 0 && t == 0) {
                    // Frequency mode init
                    int best = 0;
                    for (int h = 1; h < H; ++h)
                        if (fam.frequency[l * H + h] > fam.frequency[l * H + best]) best = h;
                    chains[t][l] = {best, best, best, best};
                } else {
                    chains[t][l] = {draw_h(), draw_h(), draw_h(), draw_h()};
                }
            }
            frag_sum[t].assign(N, 0.0);
            for (int i = 0; i < N; ++i) {
                double s = 0.0;
                for (int l = 0; l < L; ++l)
                    s += frag_locus_ev(fam.evidence[i], l, H, fam.member[i], chains[t][l]);
                frag_sum[t][i] = s;
            }
        }

        for (int iter = 0; iter < burn_in + samples; ++iter) {
            bool collect = (iter >= burn_in);

            // 1. Exact locus-block Gibbs sweep on each temperature chain
            for (int t = 0; t < kTemps; ++t) {
                double beta = betas[t];
                auto& st = chains[t];
                auto& fsum = frag_sum[t];
                for (int l = 0; l < L; ++l) {
                    int base = l * H;
                    // Subtract locus l's contribution from active fragments
                    for (int m = 0; m < 3; ++m) {
                        for (int i : active[l][m]) {
                            fsum[i] -= frag_locus_ev(fam.evidence[i], l, H, m, st[l]);
                            if (fsum[i] < 0.0) fsum[i] = 0.0;
                        }
                    }
                    // Build LL0, LL1, LL2
                    for (int a = 0; a < H; ++a) {
                        for (int b = a; b < H; ++b) {
                            double s0 = 0.0, s1 = 0.0, s2 = 0.0;
                            for (int i : active[l][0]) s0 += std::log(std::max(kTiny, fsum[i] + fam.evidence[i][base + a] + fam.evidence[i][base + b]));
                            for (int i : active[l][1]) s1 += std::log(std::max(kTiny, fsum[i] + fam.evidence[i][base + a] + fam.evidence[i][base + b]));
                            for (int i : active[l][2]) s2 += std::log(std::max(kTiny, fsum[i] + fam.evidence[i][base + a] + fam.evidence[i][base + b]));
                            LL0[a][b] = LL0[b][a] = beta * s0;
                            LL1[a][b] = LL1[b][a] = beta * s1;
                            LL2[a][b] = LL2[b][a] = beta * s2;
                        }
                    }
                    for (int a = 0; a < H; ++a) {
                        double mxA = kNegInf, mxB = kNegInf;
                        for (int b = 0; b < H; ++b) {
                            A[a][b] = logf[base + a] + logf[base + b] + LL0[a][b];
                            B[a][b] = logf[base + a] + logf[base + b] + LL1[a][b];
                            if (A[a][b] > mxA) mxA = A[a][b];
                            if (B[a][b] > mxB) mxB = B[a][b];
                        }
                        double sA = 0.0, sB = 0.0;
                        for (int b = 0; b < H; ++b) {
                            sA += std::exp(A[a][b] - mxA);
                            sB += std::exp(B[a][b] - mxB);
                        }
                        Z0[a] = mxA + std::log(sA);
                        Z1[a] = mxB + std::log(sB);
                    }
                    for (int a = 0; a < H; ++a) {
                        for (int b = 0; b < H; ++b) {
                            P01[a * H + b] = Z0[a] + Z1[b] + LL2[a][b];
                        }
                    }
                    softmax_in_place(P01, H * H);

                    // Rao-Blackwellized copy accumulation on cold chain (t == 0)
                    if (collect && t == 0) {
                        double pt0[6] = {}, pt1[6] = {};
                        for (int a = 0; a < H; ++a) {
                            for (int b = 0; b < H; ++b) {
                                double p = P01[a * H + b];
                                pt0[a] += p;
                                pt1[b] += p;
                            }
                        }
                        for (int a = 0; a < H; ++a) {
                            calls.copies[0][base + a] += pt0[a];
                            calls.copies[2][base + a] += pt1[a];
                            for (int b = 0; b < H; ++b) {
                                calls.copies[1][base + b] += pt0[a] * std::exp(A[a][b] - Z0[a]);
                                calls.copies[3][base + b] += pt1[a] * std::exp(B[a][b] - Z1[a]);
                            }
                        }
                    }

                    // Sample new state for locus l
                    int pair_idx = sample_from_probs(P01, H * H, rng);
                    int nt0 = pair_idx / H;
                    int nt1 = pair_idx % H;
                    for (int b = 0; b < H; ++b) Uprobs[b] = std::exp(A[nt0][b] - Z0[nt0]);
                    int nu0 = sample_from_probs(Uprobs, H, rng);
                    for (int b = 0; b < H; ++b) Uprobs[b] = std::exp(B[nt1][b] - Z1[nt1]);
                    int nu1 = sample_from_probs(Uprobs, H, rng);
                    st[l] = {nt0, nu0, nt1, nu1};

                    // Re-add locus l's contribution
                    for (int m = 0; m < 3; ++m) {
                        for (int i : active[l][m]) {
                            fsum[i] += frag_locus_ev(fam.evidence[i], l, H, m, st[l]);
                        }
                    }
                }

                // 2. Cross-locus swap MH move on cold chain (helps jump paralogous symmetries)
                if (L >= 2) {
                    int l1 = rng.next_int(L);
                    int l2 = (l1 + 1 + rng.next_int(L - 1)) % L;
                    auto prop = st;
                    // Propose swapping either whole locus state or a single parent's allele pair
                    int mode = rng.next_int(3);
                    if (mode == 0) {
                        std::swap(prop[l1], prop[l2]);
                    } else if (mode == 1) {
                        std::swap(prop[l1].t0, prop[l2].t0);
                        std::swap(prop[l1].u0, prop[l2].u0);
                    } else {
                        std::swap(prop[l1].t1, prop[l2].t1);
                        std::swap(prop[l1].u1, prop[l2].u1);
                    }
                    double cur_lp = 0.0, prop_lp = 0.0;
                    // Prior diff on l1, l2
                    auto locus_prior = [&](int l, const LocusState& s) {
                        int b = l * H;
                        return logf[b + s.t0] + logf[b + s.u0] + logf[b + s.t1] + logf[b + s.u1];
                    };
                    double delta = (locus_prior(l1, prop[l1]) + locus_prior(l2, prop[l2])) -
                                   (locus_prior(l1, st[l1]) + locus_prior(l2, st[l2]));
                    double ll_delta = 0.0;
                    for (int i = 0; i < N; ++i) {
                        double old_c = frag_locus_ev(fam.evidence[i], l1, H, fam.member[i], st[l1]) +
                                       frag_locus_ev(fam.evidence[i], l2, H, fam.member[i], st[l2]);
                        double new_c = frag_locus_ev(fam.evidence[i], l1, H, fam.member[i], prop[l1]) +
                                       frag_locus_ev(fam.evidence[i], l2, H, fam.member[i], prop[l2]);
                        if (old_c != new_c) {
                            double old_tot = std::max(kTiny, fsum[i]);
                            double new_tot = std::max(kTiny, fsum[i] - old_c + new_c);
                            ll_delta += std::log(new_tot) - std::log(old_tot);
                        }
                    }
                    double accept_lp = delta + beta * ll_delta;
                    if (accept_lp >= 0.0 || std::log(std::max(1e-18, rng.next_unit())) < accept_lp) {
                        st = prop;
                        for (int i = 0; i < N; ++i) {
                            double s = 0.0;
                            for (int l = 0; l < L; ++l)
                                s += frag_locus_ev(fam.evidence[i], l, H, fam.member[i], st[l]);
                            fsum[i] = s;
                        }
                    }
                }
            }

            // 3. Parallel tempering swap between adjacent temperatures
            for (int t = 0; t + 1 < kTemps; ++t) {
                // Only likelihood differs with beta!
                double ll_t = 0.0, ll_t1 = 0.0;
                for (int i = 0; i < N; ++i) {
                    ll_t += std::log(std::max(kTiny, frag_sum[t][i]));
                    ll_t1 += std::log(std::max(kTiny, frag_sum[t + 1][i]));
                }
                double acc = (betas[t] - betas[t + 1]) * (ll_t1 - ll_t);
                if (acc >= 0.0 || std::log(std::max(1e-18, rng.next_unit())) < acc) {
                    std::swap(chains[t], chains[t + 1]);
                    std::swap(frag_sum[t], frag_sum[t + 1]);
                }
            }

            // 4. Accumulate origin expectations from cold chain
            if (collect) {
                const auto& st = chains[0];
                const auto& fsum = frag_sum[0];
                for (int i = 0; i < N; ++i) {
                    double denom = fsum[i];
                    const auto& ev = fam.evidence[i];
                    int m = fam.member[i];
                    if (denom > kTiny) {
                        double inv = 1.0 / denom;
                        for (int l = 0; l < L; ++l) {
                            int b = l * H;
                            int c0 = (m == 0) ? st[l].t0 : (m == 1 ? st[l].t1 : st[l].t0);
                            int c1 = (m == 0) ? st[l].u0 : (m == 1 ? st[l].u1 : st[l].t1);
                            calls.origin[i][b + c0] += ev[b + c0] * inv;
                            calls.origin[i][b + c1] += ev[b + c1] * inv;
                        }
                    } else {
                        for (int j = 0; j < K; ++j) calls.origin[i][j] += ev[j];
                    }
                }
                total_samples += 1.0;
            }
        }
    }

    // Normalize
    double inv_s = 1.0 / total_samples;
    for (int i = 0; i < N; ++i) {
        double s = 0.0;
        for (int j = 0; j < K; ++j) {
            calls.origin[i][j] *= inv_s;
            s += calls.origin[i][j];
        }
        if (s > 0.0) for (double& x : calls.origin[i]) x /= s;
        else calls.origin[i] = fam.evidence[i];
    }
    for (int r = 0; r < 4; ++r) {
        for (int l = 0; l < L; ++l) {
            double s = 0.0;
            for (int h = 0; h < H; ++h) {
                calls.copies[r][l * H + h] *= inv_s;
                s += calls.copies[r][l * H + h];
            }
            if (s > 0.0) for (int h = 0; h < H; ++h) calls.copies[r][l * H + h] /= s;
            else for (int h = 0; h < H; ++h) calls.copies[r][l * H + h] = fam.frequency[l * H + h];
        }
    }
    return calls;
}

} // namespace panel
