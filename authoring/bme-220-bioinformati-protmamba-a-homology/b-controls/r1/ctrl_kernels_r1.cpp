#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr double INV_SQRT2 = 0.70710678118654752440;
constexpr double Z_DECAY = 0.985;
constexpr double Z_READ_GAIN = 0.65;
constexpr double EXC_LIMIT = 1.56;

struct LaneStep {
    double x;
    double a[3];
    double b[3];
    double c[3];
    int fl;      // floor(x)
    bool exact;  // x == floor(x)
};

inline void load_lane(const double* cal, int t, int lane, LaneStep& out) {
    const double* p = cal + (static_cast<size_t>(t) * 12 + lane) * 10;
    out.x = p[0];
    out.a[0] = p[1]; out.a[1] = p[2]; out.a[2] = p[3];
    out.b[0] = p[4]; out.b[1] = p[5]; out.b[2] = p[6];
    out.c[0] = p[7]; out.c[1] = p[8]; out.c[2] = p[9];
    double fl_d = std::floor(out.x);
    out.fl = static_cast<int>(fl_d);
    out.exact = (out.x == fl_d);
}

// Choice encoding: 0 -> floor (P=fl, Q=fl), 1 -> ceil (P=fl+1, Q=fl+1), 2 -> half (P=fl, Q=fl+0.5)
// Returns integer code = 2*Q (so P = code >> 1 via floor division, refined = (code & 1))
inline int8_t choice_to_code(const LaneStep& s, int ch) {
    if (s.exact || ch == 0) return static_cast<int8_t>(2 * s.fl);
    if (ch == 1) return static_cast<int8_t>(2 * (s.fl + 1));
    return static_cast<int8_t>(2 * s.fl + 1);
}

inline void choice_errors(const LaneStep& s, int ch, double& eP, double& eQ) {
    if (s.exact || ch == 0) {
        eP = static_cast<double>(s.fl) - s.x;
        eQ = eP;
    } else if (ch == 1) {
        eP = static_cast<double>(s.fl + 1) - s.x;
        eQ = eP;
    } else {
        eP = static_cast<double>(s.fl) - s.x;
        eQ = eP + 0.5;
    }
}

inline double exc_penalty(double val) {
    double av = std::abs(val);
    if (av <= 1.25) return 0.0;
    double over = av - 1.25;
    double p = 25.0 * over * over;
    if (av > 1.48) {
        double o2 = av - 1.48;
        p += 4000.0 * o2 * o2;
    }
    if (av > EXC_LIMIT) p += 1e7;
    return p;
}

// -------------------------------------------------------------------------
// Control 3: Decoupled 1-step greedy per-lane sigma-delta (ignores Z, Switch, Moved, Handoff)
// -------------------------------------------------------------------------
void solve_decoupled_naive_impl(int N, const double* cal, int8_t* codes) {
    for (int lane = 0; lane < 12; ++lane) {
        double u[3] = {0.0, 0.0, 0.0};
        double v[3] = {0.0, 0.0, 0.0};
        int num_tiles = (N + 31) / 32;
        for (int ti = 0; ti < num_tiles; ++ti) {
            int t0 = ti * 32;
            int t1 = std::min(N, t0 + 32);
            int ref_used = 0;
            for (int t = t0; t < t1; ++t) {
                LaneStep s;
                load_lane(cal, t, lane, s);
                int best_ch = 0;
                double best_cost = std::numeric_limits<double>::infinity();
                double bu[3] = {0}, bv[3] = {0};
                int max_ch = (s.exact || ref_used >= 4) ? 2 : 3;
                for (int ch = 0; ch < max_ch; ++ch) {
                    double eP, eQ;
                    choice_errors(s, ch, eP, eQ);
                    double nu[3], nv[3];
                    double cost = 0.0;
                    for (int j = 0; j < 3; ++j) {
                        nu[j] = s.a[j] * u[j] + s.b[j] * eP;
                        nv[j] = s.a[j] * v[j] + s.b[j] * eQ;
                        cost += nu[j] * nu[j] + nv[j] * nv[j];
                        cost += exc_penalty(nu[j]) + exc_penalty(nv[j]);
                    }
                    if (ch == 2) cost -= 0.002;  // naive preference for refinement
                    if (cost < best_cost) {
                        best_cost = cost;
                        best_ch = ch;
                        for (int j = 0; j < 3; ++j) { bu[j] = nu[j]; bv[j] = nv[j]; }
                    }
                }
                if (best_ch == 2) ++ref_used;
                for (int j = 0; j < 3; ++j) { u[j] = bu[j]; v[j] = bv[j]; }
                codes[t * 12 + lane] = choice_to_code(s, best_ch);
            }
        }
    }
}

// -------------------------------------------------------------------------
// Control 4: Round-0 winning strategy (independent-lane beam search W=96 + tile local search)
// Optimizes Switch, Preview, Full, single-lane Moved R^2, single-lane Handoff, IGNORING Z coupling
// -------------------------------------------------------------------------
struct SingleNode {
    double u[3];
    double v[3];
    double cost;
    int parent;
    uint8_t ch;
    uint8_t ref_cnt;
};

void solve_r0_independent_beam_impl(
    int N,
    const double* cal,
    const uint8_t* is_K,
    const uint8_t* is_M,
    const double* h_w,
    int8_t* codes
) {
    constexpr int W = 96;
    for (int lane = 0; lane < 12; ++lane) {
        std::vector<LaneStep> steps(N);
        for (int t = 0; t < N; ++t) load_lane(cal, t, lane, steps[t]);

        std::vector<std::vector<uint8_t>> back_ch(N);
        std::vector<std::vector<int>> back_par(N);

        std::vector<SingleNode> beam(1);
        std::memset(&beam[0], 0, sizeof(SingleNode));

        for (int t = 0; t < N; ++t) {
            const LaneStep& s = steps[t];
            bool tile_start = (t % 32 == 0);
            std::vector<SingleNode> cand;
            cand.reserve(beam.size() * 3);

            double w_sw = is_K[t] ? 45.0 : 0.0;
            double w_mv = is_M[t] ? 18.0 : 0.0;
            double w_ho = h_w[t] * 1.5;

            for (int bi = 0; bi < static_cast<int>(beam.size()); ++bi) {
                const SingleNode& nd = beam[bi];
                uint8_t rc = tile_start ? 0 : nd.ref_cnt;
                int max_ch = (s.exact || rc >= 4) ? 2 : 3;
                for (int ch = 0; ch < max_ch; ++ch) {
                    double eP, eQ;
                    choice_errors(s, ch, eP, eQ);
                    SingleNode nx;
                    double step_cost = 0.0;
                    double r = 0.0;
                    for (int j = 0; j < 3; ++j) {
                        nx.u[j] = s.a[j] * nd.u[j] + s.b[j] * eP;
                        nx.v[j] = s.a[j] * nd.v[j] + s.b[j] * eQ;
                        double u2 = nx.u[j] * nx.u[j];
                        double v2 = nx.v[j] * nx.v[j];
                        double d = nx.u[j] - nx.v[j];
                        step_cost += (1.0 + w_ho) * u2 + (1.4 + w_ho) * v2 + w_sw * d * d;
                        step_cost += exc_penalty(nx.u[j]) + exc_penalty(nx.v[j]);
                        r += s.c[j] * nx.v[j];
                    }
                    // Single-lane moved proxy (ignores Z!)
                    if (w_mv > 0.0) step_cost += w_mv * r * r;
                    // Also encourage keeping slow modes small
                    step_cost += 0.3 * (nx.u[2] * nx.u[2] + nx.v[2] * nx.v[2]);

                    nx.cost = nd.cost + step_cost;
                    nx.parent = bi;
                    nx.ch = static_cast<uint8_t>(ch);
                    nx.ref_cnt = rc + (ch == 2 ? 1 : 0);
                    cand.push_back(nx);
                }
            }
            if (static_cast<int>(cand.size()) > W) {
                std::nth_element(cand.begin(), cand.begin() + W, cand.end(),
                                 [](const SingleNode& a, const SingleNode& b) { return a.cost < b.cost; });
                cand.resize(W);
            }
            back_ch[t].resize(cand.size());
            back_par[t].resize(cand.size());
            for (size_t i = 0; i < cand.size(); ++i) {
                back_ch[t][i] = cand[i].ch;
                back_par[t][i] = cand[i].parent;
            }
            beam.swap(cand);
        }

        int best_idx = 0;
        for (int i = 1; i < static_cast<int>(beam.size()); ++i) {
            if (beam[i].cost < beam[best_idx].cost) best_idx = i;
        }
        std::vector<uint8_t> chosen(N);
        int cur = best_idx;
        for (int t = N - 1; t >= 0; --t) {
            chosen[t] = back_ch[t][cur];
            cur = back_par[t][cur];
        }
        for (int t = 0; t < N; ++t) {
            codes[t * 12 + lane] = choice_to_code(steps[t], chosen[t]);
        }
    }
}

// -------------------------------------------------------------------------
// Shared Coupled Pairwise Step Evaluator (13D state: U0[3], V0[3], U1[3], V1[3], Z)
// -------------------------------------------------------------------------
struct PairState {
    double u0[3], v0[3];
    double u1[3], v1[3];
    double z;
};

struct ObjWeights {
    double w_u;
    double w_v;
    double w_z;
    double w_sw;
    double w_mv;
    double w_ho;
    double w_u_slow;
    double w_v_slow;
};

inline double step_pair(
    const PairState& prev,
    const LaneStep& s0,
    const LaneStep& s1,
    int ch0,
    int ch1,
    bool is_k,
    bool is_m,
    double h,
    const ObjWeights& w,
    PairState& next
) {
    double eP0, eQ0, eP1, eQ1;
    choice_errors(s0, ch0, eP0, eQ0);
    choice_errors(s1, ch1, eP1, eQ1);

    double u2 = 0.0, v2 = 0.0, sw2 = 0.0, pen = 0.0;
    double r0 = 0.0, r1 = 0.0;
    for (int j = 0; j < 3; ++j) {
        next.u0[j] = s0.a[j] * prev.u0[j] + s0.b[j] * eP0;
        next.v0[j] = s0.a[j] * prev.v0[j] + s0.b[j] * eQ0;
        next.u1[j] = s1.a[j] * prev.u1[j] + s1.b[j] * eP1;
        next.v1[j] = s1.a[j] * prev.v1[j] + s1.b[j] * eQ1;

        u2 += next.u0[j] * next.u0[j] + next.u1[j] * next.u1[j];
        v2 += next.v0[j] * next.v0[j] + next.v1[j] * next.v1[j];
        double d0 = next.u0[j] - next.v0[j];
        double d1 = next.u1[j] - next.v1[j];
        sw2 += d0 * d0 + d1 * d1;

        r0 += s0.c[j] * next.v0[j];
        r1 += s1.c[j] * next.v1[j];

        pen += exc_penalty(next.u0[j]) + exc_penalty(next.v0[j])
             + exc_penalty(next.u1[j]) + exc_penalty(next.v1[j]);
    }
    next.z = Z_DECAY * prev.z + (r0 + r1) * INV_SQRT2;
    double z2 = next.z * next.z;
    pen += exc_penalty(next.z);

    double cost = w.w_u * u2 + w.w_v * v2 + w.w_z * z2;
    cost += w.w_u_slow * (next.u0[2] * next.u0[2] + next.u1[2] * next.u1[2]);
    cost += w.w_v_slow * (next.v0[2] * next.v0[2] + next.v1[2] * next.v1[2]);
    if (is_k) cost += w.w_sw * sw2;
    if (is_m) {
        double y0 = r0 + Z_READ_GAIN * next.z;
        double y1 = r1 + Z_READ_GAIN * next.z;
        cost += w.w_mv * (y0 * y0 + y1 * y1);
    }
    if (h > 0.0) {
        cost += w.w_ho * h * (u2 + v2 + z2);
    }
    return cost + pen;
}

// -------------------------------------------------------------------------
// Control 5a: Strong Competent Coupled 2-Step Lookahead MPC + Multi-Pass Tile Coordinate Descent
// -------------------------------------------------------------------------
void solve_strong_coupled_mpc_impl(
    int N,
    const double* cal,
    const uint8_t* is_K,
    const uint8_t* is_M,
    const double* h_w,
    int8_t* codes
) {
    ObjWeights w{1.0, 1.35, 3.8, 55.0, 12.0, 0.85, 0.6, 0.8};
    for (int p = 0; p < 6; ++p) {
        int l0 = 2 * p, l1 = 2 * p + 1;
        std::vector<LaneStep> s0(N), s1(N);
        for (int t = 0; t < N; ++t) {
            load_lane(cal, t, l0, s0[t]);
            load_lane(cal, t, l1, s1[t]);
        }

        std::vector<uint8_t> ch0_arr(N, 0), ch1_arr(N, 0);
        std::vector<PairState> states(N + 1);
        std::memset(&states[0], 0, sizeof(PairState));

        int num_tiles = (N + 31) / 32;
        std::vector<int> rcnt0(num_tiles, 0), rcnt1(num_tiles, 0);

        // Pass 1: Coupled 2-step receding-horizon lookahead MPC
        for (int ti = 0; ti < num_tiles; ++ti) {
            int t0 = ti * 32;
            int t1 = std::min(N, t0 + 32);
            int rc0 = 0, rc1 = 0;
            for (int t = t0; t < t1; ++t) {
                int m0 = (s0[t].exact || rc0 >= 4) ? 2 : 3;
                int m1 = (s1[t].exact || rc1 >= 4) ? 2 : 3;
                double best_tot = std::numeric_limits<double>::infinity();
                int b0 = 0, b1 = 0;
                PairState best_nx;

                for (int c0 = 0; c0 < m0; ++c0) {
                    for (int c1 = 0; c1 < m1; ++c1) {
                        PairState nx1;
                        double c_now = step_pair(states[t], s0[t], s1[t], c0, c1,
                                                 is_K[t], is_M[t], h_w[t], w, nx1);
                        // 2nd step lookahead
                        double c_next = 0.0;
                        if (t + 1 < N) {
                            int nrc0 = ((t + 1) % 32 == 0) ? 0 : (rc0 + (c0 == 2 ? 1 : 0));
                            int nrc1 = ((t + 1) % 32 == 0) ? 0 : (rc1 + (c1 == 2 ? 1 : 0));
                            int nm0 = (s0[t + 1].exact || nrc0 >= 4) ? 2 : 3;
                            int nm1 = (s1[t + 1].exact || nrc1 >= 4) ? 2 : 3;
                            double best2 = std::numeric_limits<double>::infinity();
                            for (int d0 = 0; d0 < nm0; ++d0) {
                                for (int d1 = 0; d1 < nm1; ++d1) {
                                    PairState nx2;
                                    double c2 = step_pair(nx1, s0[t + 1], s1[t + 1], d0, d1,
                                                          is_K[t + 1], is_M[t + 1], h_w[t + 1], w, nx2);
                                    if (c2 < best2) best2 = c2;
                                }
                            }
                            c_next = 0.95 * best2;
                        }
                        if (c_now + c_next < best_tot) {
                            best_tot = c_now + c_next;
                            b0 = c0; b1 = c1;
                            best_nx = nx1;
                        }
                    }
                }
                ch0_arr[t] = static_cast<uint8_t>(b0);
                ch1_arr[t] = static_cast<uint8_t>(b1);
                if (b0 == 2) ++rc0;
                if (b1 == 2) ++rc1;
                states[t + 1] = best_nx;
            }
            rcnt0[ti] = rc0;
            rcnt1[ti] = rc1;
        }

        // Pass 2: 3 passes of coupled windowed coordinate descent (horizon 48 tokens)
        constexpr int HOR = 48;
        for (int pass = 0; pass < 3; ++pass) {
            for (int t = 0; t < N; ++t) {
                int ti = t / 32;
                int t_end = std::min(N, t + HOR);
                // Baseline cost over [t, t_end)
                auto eval_window = [&](int cand0, int cand1) -> double {
                    PairState st = states[t];
                    double tot = 0.0;
                    for (int k = t; k < t_end; ++k) {
                        int c0 = (k == t) ? cand0 : ch0_arr[k];
                        int c1 = (k == t) ? cand1 : ch1_arr[k];
                        PairState nx;
                        tot += step_pair(st, s0[k], s1[k], c0, c1, is_K[k], is_M[k], h_w[k], w, nx);
                        st = nx;
                    }
                    return tot;
                };
                int orig0 = ch0_arr[t], orig1 = ch1_arr[t];
                double best_c = eval_window(orig0, orig1);
                int b0 = orig0, b1 = orig1;
                for (int c0 = 0; c0 < (s0[t].exact ? 1 : 3); ++c0) {
                    int nrc0 = rcnt0[ti] - (orig0 == 2 ? 1 : 0) + (c0 == 2 ? 1 : 0);
                    if (nrc0 > 4) continue;
                    for (int c1 = 0; c1 < (s1[t].exact ? 1 : 3); ++c1) {
                        int nrc1 = rcnt1[ti] - (orig1 == 2 ? 1 : 0) + (c1 == 2 ? 1 : 0);
                        if (nrc1 > 4) continue;
                        if (c0 == orig0 && c1 == orig1) continue;
                        double cv = eval_window(c0, c1);
                        if (cv + 1e-12 < best_c) {
                            best_c = cv; b0 = c0; b1 = c1;
                        }
                    }
                }
                if (b0 != orig0 || b1 != orig1) {
                    rcnt0[ti] += (b0 == 2 ? 1 : 0) - (orig0 == 2 ? 1 : 0);
                    rcnt1[ti] += (b1 == 2 ? 1 : 0) - (orig1 == 2 ? 1 : 0);
                    ch0_arr[t] = static_cast<uint8_t>(b0);
                    ch1_arr[t] = static_cast<uint8_t>(b1);
                }
                PairState nx;
                step_pair(states[t], s0[t], s1[t], ch0_arr[t], ch1_arr[t],
                          is_K[t], is_M[t], h_w[t], w, nx);
                states[t + 1] = nx;
            }
        }

        for (int t = 0; t < N; ++t) {
            codes[t * 12 + l0] = choice_to_code(s0[t], ch0_arr[t]);
            codes[t * 12 + l1] = choice_to_code(s1[t], ch1_arr[t]);
        }
    }
}

// -------------------------------------------------------------------------
// Control 5b: Strong Coupled Pairwise Beam Search (W=64, full 13D coupled state, NO Riccati/LQR)
// -------------------------------------------------------------------------
struct PairBeamNode {
    PairState st;
    double cost;
    int parent;
    uint8_t packed_ch;  // ch0 | (ch1 << 2)
    uint8_t rc0;
    uint8_t rc1;
};

void solve_strong_coupled_beam_impl(
    int N,
    const double* cal,
    const uint8_t* is_K,
    const uint8_t* is_M,
    const double* h_w,
    int8_t* codes
) {
    constexpr int W = 64;
    ObjWeights w{1.0, 1.35, 3.8, 60.0, 14.0, 0.9, 0.35, 0.5};

    for (int p = 0; p < 6; ++p) {
        int l0 = 2 * p, l1 = 2 * p + 1;
        std::vector<LaneStep> s0(N), s1(N);
        for (int t = 0; t < N; ++t) {
            load_lane(cal, t, l0, s0[t]);
            load_lane(cal, t, l1, s1[t]);
        }

        std::vector<std::vector<uint8_t>> back_ch(N);
        std::vector<std::vector<int>> back_par(N);

        std::vector<PairBeamNode> beam(1);
        std::memset(&beam[0], 0, sizeof(PairBeamNode));

        for (int t = 0; t < N; ++t) {
            bool tile_start = (t % 32 == 0);
            std::vector<PairBeamNode> cand;
            cand.reserve(beam.size() * 9);

            for (int bi = 0; bi < static_cast<int>(beam.size()); ++bi) {
                const PairBeamNode& nd = beam[bi];
                uint8_t rc0 = tile_start ? 0 : nd.rc0;
                uint8_t rc1 = tile_start ? 0 : nd.rc1;
                int m0 = (s0[t].exact || rc0 >= 4) ? 2 : 3;
                int m1 = (s1[t].exact || rc1 >= 4) ? 2 : 3;
                for (int c0 = 0; c0 < m0; ++c0) {
                    for (int c1 = 0; c1 < m1; ++c1) {
                        PairBeamNode nx;
                        double sc = step_pair(nd.st, s0[t], s1[t], c0, c1,
                                              is_K[t], is_M[t], h_w[t], w, nx.st);
                        nx.cost = nd.cost + sc;
                        nx.parent = bi;
                        nx.packed_ch = static_cast<uint8_t>(c0 | (c1 << 2));
                        nx.rc0 = rc0 + (c0 == 2 ? 1 : 0);
                        nx.rc1 = rc1 + (c1 == 2 ? 1 : 0);
                        cand.push_back(nx);
                    }
                }
            }
            if (static_cast<int>(cand.size()) > W) {
                std::nth_element(cand.begin(), cand.begin() + W, cand.end(),
                                 [](const PairBeamNode& a, const PairBeamNode& b) { return a.cost < b.cost; });
                cand.resize(W);
            }
            back_ch[t].resize(cand.size());
            back_par[t].resize(cand.size());
            for (size_t i = 0; i < cand.size(); ++i) {
                back_ch[t][i] = cand[i].packed_ch;
                back_par[t][i] = cand[i].parent;
            }
            beam.swap(cand);
        }

        int best_idx = 0;
        for (int i = 1; i < static_cast<int>(beam.size()); ++i) {
            if (beam[i].cost < beam[best_idx].cost) best_idx = i;
        }
        std::vector<uint8_t> chosen(N);
        int cur = best_idx;
        for (int t = N - 1; t >= 0; --t) {
            chosen[t] = back_ch[t][cur];
            cur = back_par[t][cur];
        }
        for (int t = 0; t < N; ++t) {
            int c0 = chosen[t] & 3;
            int c1 = (chosen[t] >> 2) & 3;
            codes[t * 12 + l0] = choice_to_code(s0[t], c0);
            codes[t * 12 + l1] = choice_to_code(s1[t], c1);
        }
    }
}

}  // namespace

extern "C" {

void solve_decoupled_naive(int N, const double* cal, int8_t* codes) {
    solve_decoupled_naive_impl(N, cal, codes);
}

void solve_r0_independent_beam(
    int N, const double* cal, const uint8_t* is_K, const uint8_t* is_M, const double* h_w, int8_t* codes
) {
    solve_r0_independent_beam_impl(N, cal, is_K, is_M, h_w, codes);
}

void solve_strong_coupled_mpc(
    int N, const double* cal, const uint8_t* is_K, const uint8_t* is_M, const double* h_w, int8_t* codes
) {
    solve_strong_coupled_mpc_impl(N, cal, is_K, is_M, h_w, codes);
}

void solve_strong_coupled_beam(
    int N, const double* cal, const uint8_t* is_K, const uint8_t* is_M, const double* h_w, int8_t* codes
) {
    solve_strong_coupled_beam_impl(N, cal, is_K, is_M, h_w, codes);
}

}
