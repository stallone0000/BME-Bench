#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>

namespace {

inline void pack_lane_tile(
    uint8_t* out19,
    const int8_t* nib32,
    const int* ref_offs,
    int k
) {
    for (int m = 0; m < 16; ++m) {
        uint8_t lo = static_cast<uint8_t>(nib32[2 * m] & 0x0F);
        uint8_t hi = static_cast<uint8_t>(nib32[2 * m + 1] & 0x0F);
        out19[m] = static_cast<uint8_t>(lo | (hi << 4));
    }
    uint32_t word = static_cast<uint32_t>(k & 0x7);
    for (int j = 0; j < k; ++j) {
        word |= (static_cast<uint32_t>(ref_offs[j] & 0x1F) << (3 + 5 * j));
    }
    out19[16] = static_cast<uint8_t>(word & 0xFF);
    out19[17] = static_cast<uint8_t>((word >> 8) & 0xFF);
    out19[18] = static_cast<uint8_t>((word >> 16) & 0xFF);
}

struct StepInfo {
    double x, fx, cx;
    double a0, a1, a2;
    double b0, b1, b2;
    double c0, c1, c2;
    bool is_int;
    bool is_moved;
    bool is_handoff;
};

}  // namespace

extern "C" {

// Mode 0: static nearest-integer + top-4 fractional error refinements (Ctrl 3)
// Mode 1: weighted 1-step error-feedback + greedy tile refinement (Ctrl 4a)
// Mode 2: exact backward Riccati 3x3 LQR + forward greedy + tile refinement (Ctrl 4b)
void compress_control(
    const double* cal,          // (N, 12, 10) contiguous
    const uint8_t* moved_mask,  // (N,)
    const uint8_t* handoff_mask,// (N,)
    int N,
    int mode,
    double w_fast,
    double w_inter,
    double w_slow,
    double w_moved,
    double w_handoff,
    uint8_t* out_bytes          // (ceil(N/32) * 12 * 19)
) {
    const int LANES = 12;
    const int n_tiles = (N + 31) / 32;
    std::memset(out_bytes, 0, static_cast<size_t>(n_tiles) * LANES * 19);

    std::vector<StepInfo> st(N);
    std::vector<double> P00, P01, P02, P11, P12, P22;
    if (mode == 2) {
        P00.resize(N + 1, 0.0);
        P01.resize(N + 1, 0.0);
        P02.resize(N + 1, 0.0);
        P11.resize(N + 1, 0.0);
        P12.resize(N + 1, 0.0);
        P22.resize(N + 1, 0.0);
    }

    for (int lane = 0; lane < LANES; ++lane) {
        for (int t = 0; t < N; ++t) {
            const double* p = cal + (static_cast<size_t>(t) * LANES + lane) * 10;
            StepInfo& s = st[t];
            s.x = p[0];
            s.fx = std::floor(s.x);
            s.cx = std::ceil(s.x);
            s.is_int = (s.x == s.fx);
            s.a0 = p[1]; s.a1 = p[2]; s.a2 = p[3];
            s.b0 = p[4]; s.b1 = p[5]; s.b2 = p[6];
            s.c0 = p[7]; s.c1 = p[8]; s.c2 = p[9];
            s.is_moved = (moved_mask[t] != 0);
            s.is_handoff = (handoff_mask[t] != 0);
        }

        if (mode == 0) {
            // Static nearest rounding + top-4 |frac - 0.5| nearest-to-0.5 refinements
            for (int tile = 0; tile < n_tiles; ++tile) {
                int t0 = tile * 32;
                int t1 = std::min(N, t0 + 32);
                int8_t nib[32] = {0};
                std::pair<double, int> cands[32];
                int nc = 0;
                for (int off = 0; off < t1 - t0; ++off) {
                    const StepInfo& s = st[t0 + off];
                    if (s.is_int) {
                        nib[off] = static_cast<int8_t>(std::llround(s.fx));
                    } else {
                        double q_near = (s.x - s.fx < 0.5) ? s.fx : s.cx;
                        nib[off] = static_cast<int8_t>(std::llround(q_near));
                        double err_near = std::abs(q_near - s.x);
                        double err_half = std::abs((s.fx + 0.5) - s.x);
                        if (err_half < err_near) {
                            cands[nc++] = {err_near - err_half, off};
                        }
                    }
                }
                std::sort(cands, cands + nc, [](const auto& a, const auto& b) {
                    return a.first > b.first;
                });
                int k = std::min(4, nc);
                int refs[4];
                for (int j = 0; j < k; ++j) {
                    refs[j] = cands[j].second;
                    nib[refs[j]] = static_cast<int8_t>(std::llround(st[t0 + refs[j]].fx));
                }
                std::sort(refs, refs + k);
                pack_lane_tile(out_bytes + (static_cast<size_t>(tile) * LANES + lane) * 19, nib, refs, k);
            }
            continue;
        }

        if (mode == 2) {
            // Backward Riccati recursion:
            // J_t(e) = e^T Q_t e + min_u J_{t+1}(A_{t+1} e + B_{t+1} u)
            // Using standard continuous-relaxation LQR Riccati (or open-loop A^T P A + Q_t
            // with damping for discrete quantized input feedback).
            // Actually, compute exact continuous LQR Riccati with scalar control u:
            // Given P_{t+1}, for state e_t at time t (after u_t is chosen):
            // V_t(e_t) = e_t^T Q_t e_t + e_t^T A_{t+1}^T (P_{t+1} - P_{t+1} B_{t+1} (B_{t+1}^T P_{t+1} B_{t+1} + r)^{-1} B_{t+1}^T P_{t+1}) A_{t+1} e_t
            // where r models quantization control regularization!
            const double reg = 0.08;
            double p00 = 0, p01 = 0, p02 = 0, p11 = 0, p12 = 0, p22 = 0;
            for (int t = N - 1; t >= 0; --t) {
                const StepInfo& s = st[t];
                // Stage cost Q_t
                double q00 = w_fast + (s.is_handoff ? w_handoff : 0.0) + (s.is_moved ? w_moved * s.c0 * s.c0 : 0.0);
                double q11 = w_inter + (s.is_handoff ? w_handoff : 0.0) + (s.is_moved ? w_moved * s.c1 * s.c1 : 0.0);
                double q22 = w_slow + (s.is_handoff ? w_handoff : 0.0) + (s.is_moved ? w_moved * s.c2 * s.c2 : 0.0);
                double q01 = s.is_moved ? w_moved * s.c0 * s.c1 : 0.0;
                double q02 = s.is_moved ? w_moved * s.c0 * s.c2 : 0.0;
                double q12 = s.is_moved ? w_moved * s.c1 * s.c2 : 0.0;

                if (t < N - 1) {
                    const StepInfo& nx = st[t + 1];
                    // K_vec = P_{t+1} * B_{t+1}
                    double pb0 = p00 * nx.b0 + p01 * nx.b1 + p02 * nx.b2;
                    double pb1 = p01 * nx.b0 + p11 * nx.b1 + p12 * nx.b2;
                    double pb2 = p02 * nx.b0 + p12 * nx.b1 + p22 * nx.b2;
                    double denom = nx.b0 * pb0 + nx.b1 * pb1 + nx.b2 * pb2 + reg;
                    double inv_d = 1.0 / denom;
                    // M = P_{t+1} - (pb pb^T) / denom
                    double m00 = p00 - pb0 * pb0 * inv_d;
                    double m01 = p01 - pb0 * pb1 * inv_d;
                    double m02 = p02 - pb0 * pb2 * inv_d;
                    double m11 = p11 - pb1 * pb1 * inv_d;
                    double m12 = p12 - pb1 * pb2 * inv_d;
                    double m22 = p22 - pb2 * pb2 * inv_d;
                    // P_t = Q_t + A_{t+1} M A_{t+1}
                    p00 = q00 + nx.a0 * nx.a0 * m00;
                    p01 = q01 + nx.a0 * nx.a1 * m01;
                    p02 = q02 + nx.a0 * nx.a2 * m02;
                    p11 = q11 + nx.a1 * nx.a1 * m11;
                    p12 = q12 + nx.a1 * nx.a2 * m12;
                    p22 = q22 + nx.a2 * nx.a2 * m22;
                } else {
                    p00 = q00; p01 = q01; p02 = q02;
                    p11 = q11; p12 = q12; p22 = q22;
                }
                P00[t] = p00; P01[t] = p01; P02[t] = p02;
                P11[t] = p11; P12[t] = p12; P22[t] = p22;
            }
        }

        auto step_cost = [&](int t, double e0, double e1, double e2) -> double {
            double pen = 0.0;
            double m = std::max({std::abs(e0), std::abs(e1), std::abs(e2)});
            if (m > 1.15) pen += 200.0 * (m - 1.15) * (m - 1.15);
            if (mode == 2) {
                return (
                    P00[t] * e0 * e0 + P11[t] * e1 * e1 + P22[t] * e2 * e2
                    + 2.0 * (P01[t] * e0 * e1 + P02[t] * e0 * e2 + P12[t] * e1 * e2)
                    + pen
                );
            } else {
                const StepInfo& s = st[t];
                double c = w_fast * e0 * e0 + w_inter * e1 * e1 + w_slow * e2 * e2 + pen;
                if (s.is_handoff) c += w_handoff * (e0 * e0 + e1 * e1 + e2 * e2);
                if (s.is_moved) {
                    double r = s.c0 * e0 + s.c1 * e1 + s.c2 * e2;
                    c += w_moved * r * r;
                }
                return c;
            }
        };

        auto stage_cost = [&](int t, double e0, double e1, double e2) -> double {
            const StepInfo& s = st[t];
            double pen = 0.0;
            double m = std::max({std::abs(e0), std::abs(e1), std::abs(e2)});
            if (m > 1.20) pen += 500.0 * (m - 1.20) * (m - 1.20);
            double c = w_fast * e0 * e0 + w_inter * e1 * e1 + w_slow * e2 * e2 + pen;
            if (s.is_handoff) c += w_handoff * (e0 * e0 + e1 * e1 + e2 * e2);
            if (s.is_moved) {
                double r = s.c0 * e0 + s.c1 * e1 + s.c2 * e2;
                c += w_moved * r * r;
            }
            return c;
        };

        // Tile-by-tile forward greedy + greedy best-4 refinement selection with tile re-rollout
        double e0 = 0.0, e1 = 0.0, e2 = 0.0;
        for (int tile = 0; tile < n_tiles; ++tile) {
            int t0 = tile * 32;
            int t1 = std::min(N, t0 + 32);
            int len = t1 - t0;

            bool forced_ref[32] = {false};

            auto rollout_tile = [&](int8_t* nib_out, double& end_e0, double& end_e1, double& end_e2) -> double {
                double c0 = e0, c1 = e1, c2 = e2;
                double total_c = 0.0;
                for (int off = 0; off < len; ++off) {
                    int t = t0 + off;
                    const StepInfo& s = st[t];
                    double p0 = s.a0 * c0, p1 = s.a1 * c1, p2 = s.a2 * c2;
                    if (s.is_int) {
                        nib_out[off] = static_cast<int8_t>(std::llround(s.fx));
                        c0 = p0; c1 = p1; c2 = p2;
                    } else if (forced_ref[off]) {
                        double u = (s.fx + 0.5) - s.x;
                        nib_out[off] = static_cast<int8_t>(std::llround(s.fx));
                        c0 = p0 + s.b0 * u;
                        c1 = p1 + s.b1 * u;
                        c2 = p2 + s.b2 * u;
                    } else {
                        double u_lo = s.fx - s.x;
                        double u_hi = s.cx - s.x;
                        double lo0 = p0 + s.b0 * u_lo, lo1 = p1 + s.b1 * u_lo, lo2 = p2 + s.b2 * u_lo;
                        double hi0 = p0 + s.b0 * u_hi, hi1 = p1 + s.b1 * u_hi, hi2 = p2 + s.b2 * u_hi;
                        if (step_cost(t, lo0, lo1, lo2) <= step_cost(t, hi0, hi1, hi2)) {
                            nib_out[off] = static_cast<int8_t>(std::llround(s.fx));
                            c0 = lo0; c1 = lo1; c2 = lo2;
                        } else {
                            nib_out[off] = static_cast<int8_t>(std::llround(s.cx));
                            c0 = hi0; c1 = hi1; c2 = hi2;
                        }
                    }
                    total_c += stage_cost(t, c0, c1, c2);
                }
                // Terminal cost-to-go at end of tile
                if (mode == 2 && t1 < N) {
                    const StepInfo& nx = st[t1];
                    double n0 = nx.a0 * c0, n1 = nx.a1 * c1, n2 = nx.a2 * c2;
                    total_c += (
                        P00[t1] * n0 * n0 + P11[t1] * n1 * n1 + P22[t1] * n2 * n2
                        + 2.0 * (P01[t1] * n0 * n1 + P02[t1] * n0 * n2 + P12[t1] * n1 * n2)
                    );
                } else {
                    total_c += 2.0 * (w_fast * c0 * c0 + w_inter * c1 * c1 + w_slow * c2 * c2);
                }
                end_e0 = c0; end_e1 = c1; end_e2 = c2;
                return total_c;
            };

            int8_t best_nib[32] = {0};
            double be0 = 0, be1 = 0, be2 = 0;
            double best_cost = rollout_tile(best_nib, be0, be1, be2);

            int chosen_refs[4];
            int n_chosen = 0;
            for (int r = 0; r < 4; ++r) {
                int best_off = -1;
                double trial_best = best_cost;
                for (int off = 0; off < len; ++off) {
                    if (forced_ref[off] || st[t0 + off].is_int) continue;
                    forced_ref[off] = true;
                    int8_t tmp_nib[32] = {0};
                    double te0, te1, te2;
                    double c = rollout_tile(tmp_nib, te0, te1, te2);
                    forced_ref[off] = false;
                    if (c < trial_best - 1e-12) {
                        trial_best = c;
                        best_off = off;
                    }
                }
                if (best_off < 0) break;
                forced_ref[best_off] = true;
                chosen_refs[n_chosen++] = best_off;
                best_cost = rollout_tile(best_nib, be0, be1, be2);
            }
            std::sort(chosen_refs, chosen_refs + n_chosen);
            pack_lane_tile(out_bytes + (static_cast<size_t>(tile) * LANES + lane) * 19, best_nib, chosen_refs, n_chosen);
            e0 = be0; e1 = be1; e2 = be2;
        }
    }
}

}  // extern "C"
