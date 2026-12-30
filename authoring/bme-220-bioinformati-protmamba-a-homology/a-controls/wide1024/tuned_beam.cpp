#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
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
    int fl;
    bool exact;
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
    if (av <= 1.28) return 0.0;
    double over = av - 1.28;
    double p = 30.0 * over * over;
    if (av > 1.48) {
        double o2 = av - 1.48;
        p += 5000.0 * o2 * o2;
    }
    if (av > EXC_LIMIT) p += 1e7;
    return p;
}

struct PairState {
    double u0[3], v0[3];
    double u1[3], v1[3];
    double z;
};

struct BeamNode {
    PairState st;
    double cost;
    int parent;
    uint8_t packed_ch;
    uint8_t rc0;
    uint8_t rc1;
};

void solve_pair_beam(
    int N,
    int p,
    int W,
    const double* cal,
    const uint8_t* is_K,
    const uint8_t* is_M,
    const double* h_w,
    const double* params,
    int8_t* codes
) {
    // params: [w_u, w_v, w_z, w_sw_k, w_sw_cont, w_mv, w_ho, w_u_slow, w_v_slow]
    const double w_u = params[0];
    const double w_v = params[1];
    const double w_z = params[2];
    const double w_sw_k = params[3];
    const double w_sw_cont = params[4];
    const double w_mv = params[5];
    const double w_ho = params[6];
    const double w_u_slow = params[7];
    const double w_v_slow = params[8];

    int l0 = 2 * p, l1 = 2 * p + 1;
    std::vector<LaneStep> s0(N), s1(N);
    for (int t = 0; t < N; ++t) {
        load_lane(cal, t, l0, s0[t]);
        load_lane(cal, t, l1, s1[t]);
    }

    std::vector<std::vector<uint8_t>> back_ch(N);
    std::vector<std::vector<int>> back_par(N);

    std::vector<BeamNode> beam(1);
    std::memset(&beam[0], 0, sizeof(BeamNode));

    for (int t = 0; t < N; ++t) {
        bool tile_start = (t % 32 == 0);
        std::vector<BeamNode> cand;
        cand.reserve(beam.size() * 9);

        double sw_w = w_sw_cont + (is_K[t] ? w_sw_k : 0.0);
        double mv_w = is_M[t] ? w_mv : 0.0;
        double ho_w = h_w[t] * w_ho;

        for (int bi = 0; bi < static_cast<int>(beam.size()); ++bi) {
            const BeamNode& nd = beam[bi];
            uint8_t rc0 = tile_start ? 0 : nd.rc0;
            uint8_t rc1 = tile_start ? 0 : nd.rc1;
            int m0 = (s0[t].exact || rc0 >= 4) ? 2 : 3;
            int m1 = (s1[t].exact || rc1 >= 4) ? 2 : 3;
            for (int c0 = 0; c0 < m0; ++c0) {
                double eP0, eQ0;
                choice_errors(s0[t], c0, eP0, eQ0);
                double nu0[3], nv0[3];
                double u0_2 = 0.0, v0_2 = 0.0, sw0_2 = 0.0, r0 = 0.0, pen0 = 0.0;
                for (int j = 0; j < 3; ++j) {
                    nu0[j] = s0[t].a[j] * nd.st.u0[j] + s0[t].b[j] * eP0;
                    nv0[j] = s0[t].a[j] * nd.st.v0[j] + s0[t].b[j] * eQ0;
                    u0_2 += nu0[j] * nu0[j];
                    v0_2 += nv0[j] * nv0[j];
                    double d0 = nu0[j] - nv0[j];
                    sw0_2 += d0 * d0;
                    r0 += s0[t].c[j] * nv0[j];
                    pen0 += exc_penalty(nu0[j]) + exc_penalty(nv0[j]);
                }
                for (int c1 = 0; c1 < m1; ++c1) {
                    double eP1, eQ1;
                    choice_errors(s1[t], c1, eP1, eQ1);
                    BeamNode nx;
                    double u1_2 = 0.0, v1_2 = 0.0, sw1_2 = 0.0, r1 = 0.0, pen = pen0;
                    for (int j = 0; j < 3; ++j) {
                        nx.st.u0[j] = nu0[j];
                        nx.st.v0[j] = nv0[j];
                        nx.st.u1[j] = s1[t].a[j] * nd.st.u1[j] + s1[t].b[j] * eP1;
                        nx.st.v1[j] = s1[t].a[j] * nd.st.v1[j] + s1[t].b[j] * eQ1;
                        u1_2 += nx.st.u1[j] * nx.st.u1[j];
                        v1_2 += nx.st.v1[j] * nx.st.v1[j];
                        double d1 = nx.st.u1[j] - nx.st.v1[j];
                        sw1_2 += d1 * d1;
                        r1 += s1[t].c[j] * nx.st.v1[j];
                        pen += exc_penalty(nx.st.u1[j]) + exc_penalty(nx.st.v1[j]);
                    }
                    nx.st.z = Z_DECAY * nd.st.z + (r0 + r1) * INV_SQRT2;
                    double z2 = nx.st.z * nx.st.z;
                    pen += exc_penalty(nx.st.z);

                    double u2 = u0_2 + u1_2;
                    double v2 = v0_2 + v1_2;
                    double sc = w_u * u2 + w_v * v2 + w_z * z2 + sw_w * (sw0_2 + sw1_2);
                    sc += w_u_slow * (nx.st.u0[2] * nx.st.u0[2] + nx.st.u1[2] * nx.st.u1[2]);
                    sc += w_v_slow * (nx.st.v0[2] * nx.st.v0[2] + nx.st.v1[2] * nx.st.v1[2]);
                    if (mv_w > 0.0) {
                        double y0 = r0 + Z_READ_GAIN * nx.st.z;
                        double y1 = r1 + Z_READ_GAIN * nx.st.z;
                        sc += mv_w * (y0 * y0 + y1 * y1);
                    }
                    if (ho_w > 0.0) {
                        sc += ho_w * (u2 + v2 + z2);
                    }

                    // Charge each delayed observation at its source state.
                    if(t>=11 && (t-11)%8==0 && t+16<N) {
                        bool preview = (t%16==11);
                        auto& c0f=s0[t+16].c;
                        auto& c1f=s1[t+16].c;
                        double p0=0, p1=0;
                        for(int d=0;d<3;d++) {
                            p0+=c0f[d]*(preview ? nx.st.u0[d] : nx.st.v0[d]);
                            p1+=c1f[d]*(preview ? nx.st.u1[d] : nx.st.v1[d]);
                        }
                        sc+=params[preview?9:10]*(p0*p0+p1*p1);
                    }
                    nx.cost = nd.cost + sc + pen;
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
                             [](const BeamNode& a, const BeamNode& b) { return a.cost < b.cost; });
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

}  // namespace

extern "C" {

void solve_tuned_coupled_beam(
    int N,
    int W,
    const double* cal,
    const uint8_t* is_K,
    const uint8_t* is_M,
    const double* h_w,
    const double* params,
    int8_t* codes
) {
    // Run 6 pairs across 2 threads
    auto worker = [&](int start_p, int end_p) {
        for (int p = start_p; p < end_p; ++p) {
            solve_pair_beam(N, p, W, cal, is_K, is_M, h_w, params, codes);
        }
    };
    std::thread t1(worker, 0, 3);
    worker(3, 6);
    t1.join();
}

}
