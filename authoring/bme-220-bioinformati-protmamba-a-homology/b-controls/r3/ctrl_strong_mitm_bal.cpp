#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr double INV_SQRT2 = 0.70710678118654752440;
constexpr double INV_12 = 1.0 / 12.0;

struct PairState {
    double u0[3], v0[3];
    double u1[3], v1[3];
    double z;
    double cost;
    uint8_t r0, r1;
    uint8_t c0[32], c1[32];
};

struct HalfSum {
    double s;
    double cost;
    uint16_t i0, i1, i2;
};

inline double max_abs_state(const PairState& st) {
    double m = std::fabs(st.z);
    for (int j = 0; j < 3; ++j) {
        m = std::max(m, std::fabs(st.u0[j]));
        m = std::max(m, std::fabs(st.v0[j]));
        m = std::max(m, std::fabs(st.u1[j]));
        m = std::max(m, std::fabs(st.v1[j]));
    }
    return m;
}

inline void write_archive(
    int N,
    const std::vector<int8_t>& P_out,
    const std::vector<uint8_t>& R_out,
    uint8_t* out
) {
    int n_tiles = (N + 31) / 32;
    std::memset(out, 0, static_cast<size_t>(n_tiles) * 12 * 19);
    for (int tile = 0; tile < n_tiles; ++tile) {
        int base = tile * 32;
        int live = std::min(32, N - base);
        for (int l = 0; l < 12; ++l) {
            uint8_t* rec = out + (tile * 12 + l) * 19;
            int ref_pos[4];
            int k = 0;
            for (int s = 0; s < live; ++s) {
                int idx = (base + s) * 12 + l;
                int8_t nib = P_out[idx];
                uint8_t u4 = static_cast<uint8_t>(nib & 0x0F);
                if ((s & 1) == 0) {
                    rec[s >> 1] |= u4;
                } else {
                    rec[s >> 1] |= static_cast<uint8_t>(u4 << 4);
                }
                if (R_out[idx] && k < 4) {
                    ref_pos[k++] = s;
                }
            }
            uint32_t word = static_cast<uint32_t>(k);
            for (int j = 0; j < k; ++j) {
                word |= (static_cast<uint32_t>(ref_pos[j]) << (3 + 5 * j));
            }
            rec[16] = static_cast<uint8_t>(word & 0xFF);
            rec[17] = static_cast<uint8_t>((word >> 8) & 0xFF);
            rec[18] = static_cast<uint8_t>((word >> 16) & 0xFF);
        }
    }
}

} // namespace

extern "C" void solve_strong_pair_beam_mitm_bal(
    int N,
    const double* sig,
    const uint8_t* is_K,
    const uint8_t* is_M,
    const double* h_w,
    int beam_W,
    int top_M,
    double w_sw,
    double w_uv,
    double w_sh,
    double w_mv,
    double w_ho,
    double w_reg,
    double w_q,
    uint8_t* out
) {
    std::vector<int8_t> P_out(static_cast<size_t>(N) * 12, 0);
    std::vector<uint8_t> R_out(static_cast<size_t>(N) * 12, 0);

    std::vector<int> seg_ends;
    std::vector<int> seg_qtype;
    for (int t = 11; t + 16 < N; t += 8) {
        seg_ends.push_back(t);
        seg_qtype.push_back(((t - 11) % 16 == 0) ? 1 : 2);
    }
    if (seg_ends.empty() || seg_ends.back() < N - 1) {
        seg_ends.push_back(N - 1);
        seg_qtype.push_back(0);
    }

    PairState cur[6];
    for (int p = 0; p < 6; ++p) std::memset(&cur[p], 0, sizeof(PairState));

    std::vector<PairState> top_cand[6];
    std::vector<double> top_proj[6];
    std::vector<HalfSum> left_sums, right_sums;

    int seg_s = 0;
    for (size_t si = 0; si < seg_ends.size(); ++si) {
        int seg_e = seg_ends[si];
        int qtype = seg_qtype[si];
        int seg_len = seg_e - seg_s + 1;

        #pragma omp parallel for schedule(static) num_threads(2)
        for (int p = 0; p < 6; ++p) {
            int l0 = 2 * p;
            int l1 = 2 * p + 1;

            std::vector<PairState> beam, next_beam;
            beam.reserve(beam_W);
            next_beam.reserve(beam_W * 9);

            PairState root = cur[p];
            root.cost = 0.0;
            beam.push_back(root);

            for (int step = 0; step < seg_len; ++step) {
                int t = seg_s + step;
                bool reset_tile = (t % 32 == 0);
                const double* s0 = sig + (static_cast<size_t>(t) * 12 + l0) * 10;
                const double* s1 = sig + (static_cast<size_t>(t) * 12 + l1) * 10;

                double x0 = s0[0], x1 = s1[0];
                double f0 = std::floor(x0), f1 = std::floor(x1);
                bool int0 = (x0 == f0), int1 = (x1 == f1);

                double dP0[3], dQ0[3], dP1[3], dQ1[3];
                uint8_t rc0[3], rc1[3];
                int n0 = 0, n1 = 0;
                if (int0) {
                    dP0[0] = 0.0; dQ0[0] = 0.0; rc0[0] = 0; n0 = 1;
                } else {
                    dP0[0] = f0 - x0;       dQ0[0] = f0 - x0;       rc0[0] = 0;
                    dP0[1] = f0 - x0;       dQ0[1] = f0 + 0.5 - x0; rc0[1] = 1;
                    dP0[2] = f0 + 1.0 - x0; dQ0[2] = f0 + 1.0 - x0; rc0[2] = 0;
                    n0 = 3;
                }
                if (int1) {
                    dP1[0] = 0.0; dQ1[0] = 0.0; rc1[0] = 0; n1 = 1;
                } else {
                    dP1[0] = f1 - x1;       dQ1[0] = f1 - x1;       rc1[0] = 0;
                    dP1[1] = f1 - x1;       dQ1[1] = f1 + 0.5 - x1; rc1[1] = 1;
                    dP1[2] = f1 + 1.0 - x1; dQ1[2] = f1 + 1.0 - x1; rc1[2] = 0;
                    n1 = 3;
                }

                bool k_flag = is_K[t] != 0;
                bool m_flag = is_M[t] != 0;
                double hw = h_w[t];

                next_beam.clear();
                for (const auto& st : beam) {
                    uint8_t base_r0 = reset_tile ? 0 : st.r0;
                    uint8_t base_r1 = reset_tile ? 0 : st.r1;

                    for (int a = 0; a < n0; ++a) {
                        uint8_t nr0 = base_r0 + rc0[a];
                        if (nr0 > 4) continue;
                        double u0[3], v0[3];
                        double r_val0 = 0.0;
                        double exc0 = 0.0;
                        for (int j = 0; j < 3; ++j) {
                            u0[j] = s0[1 + j] * st.u0[j] + s0[4 + j] * dP0[a];
                            v0[j] = s0[1 + j] * st.v0[j] + s0[4 + j] * dQ0[a];
                            r_val0 += s0[7 + j] * v0[j];
                            exc0 = std::max(exc0, std::max(std::fabs(u0[j]), std::fabs(v0[j])));
                        }
                        if (exc0 > 1.50) continue;

                        for (int b = 0; b < n1; ++b) {
                            uint8_t nr1 = base_r1 + rc1[b];
                            if (nr1 > 4) continue;
                            double u1[3], v1[3];
                            double r_val1 = 0.0;
                            double exc = exc0;
                            for (int j = 0; j < 3; ++j) {
                                u1[j] = s1[1 + j] * st.u1[j] + s1[4 + j] * dP1[b];
                                v1[j] = s1[1 + j] * st.v1[j] + s1[4 + j] * dQ1[b];
                                r_val1 += s1[7 + j] * v1[j];
                                exc = std::max(exc, std::max(std::fabs(u1[j]), std::fabs(v1[j])));
                            }
                            double zn = 0.985 * st.z + (r_val0 + r_val1) * INV_SQRT2;
                            exc = std::max(exc, std::fabs(zn));
                            if (exc > 1.50) continue;

                            double sc = w_sh * zn * zn;
                            double u2 = 0.0, v2 = 0.0, sw2 = 0.0;
                            for (int j = 0; j < 3; ++j) {
                                u2 += u0[j] * u0[j] + u1[j] * u1[j];
                                v2 += v0[j] * v0[j] + v1[j] * v1[j];
                                double d0 = u0[j] - v0[j];
                                double d1 = u1[j] - v1[j];
                                sw2 += d0 * d0 + d1 * d1;
                            }
                            sc += (k_flag ? w_sw : w_uv) * sw2;
                            if (m_flag) {
                                double y0 = r_val0 + 0.65 * zn;
                                double y1 = r_val1 + 0.65 * zn;
                                sc += w_mv * (y0 * y0 + y1 * y1);
                            }
                            if (hw > 0.0) {
                                sc += w_ho * hw * (u2 + v2 + zn * zn);
                            }
                            sc += w_reg * (u2 + v2);
                            if (exc > 1.32) {
                                double ov = exc - 1.32;
                                sc += 80.0 * ov * ov;
                            }

                            PairState ns;
                            for (int j = 0; j < 3; ++j) {
                                ns.u0[j] = u0[j]; ns.v0[j] = v0[j];
                                ns.u1[j] = u1[j]; ns.v1[j] = v1[j];
                            }
                            ns.z = zn;
                            ns.cost = st.cost + sc;
                            ns.r0 = nr0;
                            ns.r1 = nr1;
                            std::memcpy(ns.c0, st.c0, step);
                            std::memcpy(ns.c1, st.c1, step);
                            ns.c0[step] = static_cast<uint8_t>(a);
                            ns.c1[step] = static_cast<uint8_t>(b);
                            next_beam.push_back(ns);
                        }
                    }
                }

                if (next_beam.empty()) {
                    for (const auto& st : beam) {
                        uint8_t base_r0 = reset_tile ? 0 : st.r0;
                        uint8_t base_r1 = reset_tile ? 0 : st.r1;
                        PairState best_ns;
                        double best_exc = 1e9;
                        for (int a = 0; a < n0; ++a) {
                            if (base_r0 + rc0[a] > 4) continue;
                            for (int b = 0; b < n1; ++b) {
                                if (base_r1 + rc1[b] > 4) continue;
                                PairState ns = st;
                                ns.r0 = base_r0 + rc0[a];
                                ns.r1 = base_r1 + rc1[b];
                                double r_val0 = 0.0, r_val1 = 0.0;
                                for (int j = 0; j < 3; ++j) {
                                    ns.u0[j] = s0[1 + j] * st.u0[j] + s0[4 + j] * dP0[a];
                                    ns.v0[j] = s0[1 + j] * st.v0[j] + s0[4 + j] * dQ0[a];
                                    ns.u1[j] = s1[1 + j] * st.u1[j] + s1[4 + j] * dP1[b];
                                    ns.v1[j] = s1[1 + j] * st.v1[j] + s1[4 + j] * dQ1[b];
                                    r_val0 += s0[7 + j] * ns.v0[j];
                                    r_val1 += s1[7 + j] * ns.v1[j];
                                }
                                ns.z = 0.985 * st.z + (r_val0 + r_val1) * INV_SQRT2;
                                double e = max_abs_state(ns);
                                if (e < best_exc) {
                                    best_exc = e;
                                    ns.cost = st.cost + 1000.0 * e * e;
                                    ns.c0[step] = static_cast<uint8_t>(a);
                                    ns.c1[step] = static_cast<uint8_t>(b);
                                    best_ns = ns;
                                }
                            }
                        }
                        next_beam.push_back(best_ns);
                    }
                }

                if (static_cast<int>(next_beam.size()) > beam_W) {
                    std::nth_element(
                        next_beam.begin(),
                        next_beam.begin() + beam_W,
                        next_beam.end(),
                        [](const PairState& x, const PairState& y) { return x.cost < y.cost; }
                    );
                    next_beam.resize(beam_W);
                }
                beam.swap(next_beam);
            }

            std::sort(beam.begin(), beam.end(), [](const PairState& x, const PairState& y) {
                return x.cost < y.cost;
            });

            top_cand[p].clear();
            top_proj[p].clear();

            if (qtype == 0) {
                top_cand[p].push_back(beam[0]);
                top_proj[p].push_back(0.0);
            } else {
                int t_read = seg_e + 16;
                const double* c0 = sig + (static_cast<size_t>(t_read) * 12 + l0) * 10 + 7;
                const double* c1 = sig + (static_cast<size_t>(t_read) * 12 + l1) * 10 + 7;
                for (size_t bi = 0; bi < beam.size() && static_cast<int>(top_cand[p].size()) < top_M; ++bi) {
                    const auto& st = beam[bi];
                    double proj = 0.0;
                    if (qtype == 1) {
                        for (int j = 0; j < 3; ++j) proj += c0[j] * st.u0[j] + c1[j] * st.u1[j];
                    } else {
                        for (int j = 0; j < 3; ++j) proj += c0[j] * st.v0[j] + c1[j] * st.v1[j];
                    }
                    bool dup = false;
                    for (double prev : top_proj[p]) {
                        if (std::fabs(prev - proj) < 1e-11) { dup = true; break; }
                    }
                    if (!dup) {
                        top_cand[p].push_back(st);
                        top_proj[p].push_back(proj);
                    }
                }
                if (top_cand[p].empty()) {
                    top_cand[p].push_back(beam[0]);
                    top_proj[p].push_back(0.0);
                }
            }
        }

        int chosen[6] = {0, 0, 0, 0, 0, 0};
        if (qtype != 0) {
            left_sums.clear();
            right_sums.clear();
            int n0 = static_cast<int>(top_cand[0].size());
            int n1 = static_cast<int>(top_cand[1].size());
            int n2 = static_cast<int>(top_cand[2].size());
            int n3 = static_cast<int>(top_cand[3].size());
            int n4 = static_cast<int>(top_cand[4].size());
            int n5 = static_cast<int>(top_cand[5].size());

            left_sums.reserve(static_cast<size_t>(n0) * n1 * n2);
            for (int i = 0; i < n0; ++i)
                for (int j = 0; j < n1; ++j)
                    for (int k = 0; k < n2; ++k)
                        left_sums.push_back({
                            top_proj[0][i] + top_proj[1][j] + top_proj[2][k],
                            top_cand[0][i].cost + top_cand[1][j].cost + top_cand[2][k].cost,
                            static_cast<uint16_t>(i), static_cast<uint16_t>(j), static_cast<uint16_t>(k)
                        });

            right_sums.reserve(static_cast<size_t>(n3) * n4 * n5);
            for (int i = 0; i < n3; ++i)
                for (int j = 0; j < n4; ++j)
                    for (int k = 0; k < n5; ++k)
                        right_sums.push_back({
                            top_proj[3][i] + top_proj[4][j] + top_proj[5][k],
                            top_cand[3][i].cost + top_cand[4][j].cost + top_cand[5][k].cost,
                            static_cast<uint16_t>(i), static_cast<uint16_t>(j), static_cast<uint16_t>(k)
                        });

            std::sort(left_sums.begin(), left_sums.end(), [](const HalfSum& a, const HalfSum& b) {
                return a.s < b.s;
            });
            std::sort(right_sums.begin(), right_sums.end(), [](const HalfSum& a, const HalfSum& b) {
                return a.s < b.s;
            });

            double best_obj = std::numeric_limits<double>::infinity();
            int R = static_cast<int>(right_sums.size()) - 1;
            int r_size = static_cast<int>(right_sums.size());
            for (size_t L = 0; L < left_sums.size(); ++L) {
                double target = -left_sums[L].s;
                while (R > 0 && right_sums[R].s > target) --R;
                // Scan a modest band around exact cancellation to minimize trajectory cost!
                int lo = std::max(0, R - 18);
                int hi = std::min(r_size - 1, R + 18);
                for (int idx = lo; idx <= hi; ++idx) {
                    double tot_s = left_sums[L].s + right_sums[idx].s;
                    double qerr = tot_s * tot_s * INV_12;
                    double obj = left_sums[L].cost + right_sums[idx].cost + w_q * qerr;
                    if (obj < best_obj) {
                        best_obj = obj;
                        chosen[0] = left_sums[L].i0;
                        chosen[1] = left_sums[L].i1;
                        chosen[2] = left_sums[L].i2;
                        chosen[3] = right_sums[idx].i0;
                        chosen[4] = right_sums[idx].i1;
                        chosen[5] = right_sums[idx].i2;
                    }
                }
            }
        }

        for (int p = 0; p < 6; ++p) {
            const auto& win = top_cand[p][chosen[p]];
            int l0 = 2 * p, l1 = 2 * p + 1;
            for (int step = 0; step < seg_len; ++step) {
                int t = seg_s + step;
                double x0 = sig[(static_cast<size_t>(t) * 12 + l0) * 10];
                double x1 = sig[(static_cast<size_t>(t) * 12 + l1) * 10];
                int f0 = static_cast<int>(std::floor(x0));
                int f1 = static_cast<int>(std::floor(x1));
                uint8_t a = win.c0[step];
                uint8_t b = win.c1[step];
                int idx0 = t * 12 + l0;
                int idx1 = t * 12 + l1;
                if (x0 == static_cast<double>(f0)) {
                    P_out[idx0] = static_cast<int8_t>(f0); R_out[idx0] = 0;
                } else if (a == 0) {
                    P_out[idx0] = static_cast<int8_t>(f0); R_out[idx0] = 0;
                } else if (a == 1) {
                    P_out[idx0] = static_cast<int8_t>(f0); R_out[idx0] = 1;
                } else {
                    P_out[idx0] = static_cast<int8_t>(f0 + 1); R_out[idx0] = 0;
                }
                if (x1 == static_cast<double>(f1)) {
                    P_out[idx1] = static_cast<int8_t>(f1); R_out[idx1] = 0;
                } else if (b == 0) {
                    P_out[idx1] = static_cast<int8_t>(f1); R_out[idx1] = 0;
                } else if (b == 1) {
                    P_out[idx1] = static_cast<int8_t>(f1); R_out[idx1] = 1;
                } else {
                    P_out[idx1] = static_cast<int8_t>(f1 + 1); R_out[idx1] = 0;
                }
            }
            cur[p] = win;
        }
        seg_s = seg_e + 1;
    }

    write_archive(N, P_out, R_out, out);
}
