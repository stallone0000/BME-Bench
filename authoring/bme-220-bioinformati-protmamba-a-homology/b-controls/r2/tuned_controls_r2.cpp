#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr int LANES = 12;
constexpr int PAIRS = 6;
constexpr int TILE = 32;
constexpr double INV_SQRT2 = 0.70710678118654752440084436210485;
constexpr double Z_DECAY = 0.985;
constexpr double Y_ZCOEF = 0.65;

inline int get_choices(double x, int8_t nibs[3], uint8_t refs[3], double pvals[3], double qvals[3]) {
    double fl = std::floor(x);
    double ce = std::ceil(x);
    if (x == fl) {
        int8_t iv = static_cast<int8_t>(fl);
        nibs[0] = iv; refs[0] = 0; pvals[0] = fl; qvals[0] = fl;
        return 1;
    }
    int8_t iv = static_cast<int8_t>(fl);
    int8_t ic = static_cast<int8_t>(ce);
    nibs[0] = iv; refs[0] = 0; pvals[0] = fl; qvals[0] = fl;
    nibs[1] = ic; refs[1] = 0; pvals[1] = ce; qvals[1] = ce;
    nibs[2] = iv; refs[2] = 1; pvals[2] = fl; qvals[2] = fl + 0.5;
    return 3;
}

void pack_archive(
    int N,
    const std::vector<int8_t>& nib_all,
    const std::vector<uint8_t>& ref_all,
    uint8_t* out_bytes
) {
    int n_tiles = (N + TILE - 1) / TILE;
    std::memset(out_bytes, 0, static_cast<size_t>(n_tiles) * LANES * 19);
    for (int tau = 0; tau < n_tiles; ++tau) {
        int t0 = tau * TILE;
        int len = std::min(TILE, N - t0);
        for (int l = 0; l < LANES; ++l) {
            uint8_t* rec = out_bytes + (static_cast<size_t>(tau) * LANES + l) * 19;
            uint32_t word = 0;
            uint32_t k = 0;
            for (int off = 0; off < len; ++off) {
                int idx = (t0 + off) * LANES + l;
                uint8_t nib = static_cast<uint8_t>(nib_all[idx]) & 0x0F;
                if ((off & 1) == 0) rec[off >> 1] |= nib;
                else rec[off >> 1] |= static_cast<uint8_t>(nib << 4);
                if (ref_all[idx]) {
                    word |= (static_cast<uint32_t>(off) << (3 + 5 * k));
                    ++k;
                }
            }
            word |= (k & 0x7u);
            rec[16] = static_cast<uint8_t>(word & 0xFFu);
            rec[17] = static_cast<uint8_t>((word >> 8) & 0xFFu);
            rec[18] = static_cast<uint8_t>((word >> 16) & 0xFFu);
        }
    }
}

struct LaneNode {
    double u[3];
    double v[3];
    double z;
    double cum;
    double score;
    int parent;
    int8_t nib;
    uint8_t ref;
    uint8_t k_used;
};

void solve_single_lane(
    int N,
    int l,
    const double* sig,
    const uint8_t* is_K,
    const uint8_t* is_M,
    const double* h_w,
    const double* partner_R,  // nullptr if independent
    const uint8_t* partner_M, // nullptr if independent
    int W,
    double w_sw,
    double w_pr,
    double w_fu,
    double w_sh,
    double w_mv,
    double w_ho,
    std::vector<int8_t>& nib_out,
    std::vector<uint8_t>& ref_out,
    std::vector<double>& R_out
) {
    std::vector<uint8_t> has_dp(N, 0), has_dq(N, 0);
    for (int t = 27; t < N; t += 16) has_dp[t - 16] = 1;
    for (int t = 35; t < N; t += 16) has_dq[t - 16] = 1;

    std::vector<int> next_dp(N, -1), next_dq(N, -1);
    int ndp = -1, ndq = -1;
    for (int t = N - 1; t >= 0; --t) {
        if (has_dp[t]) ndp = t;
        if (has_dq[t]) ndq = t;
        next_dp[t] = ndp;
        next_dq[t] = ndq;
    }

    std::vector<std::vector<LaneNode>> hist(N);
    std::vector<LaneNode> beam;
    LaneNode init{};
    beam.push_back(init);

    for (int t = 0; t < N; ++t) {
        bool tile_start = (t % TILE) == 0;
        const double* s = sig + (t * LANES + l) * 10;
        double x = s[0];
        const double* A = s + 1;
        const double* B = s + 4;
        const double* C = s + 7;
        const double* C_fut = (t + 16 < N) ? (sig + ((t + 16) * LANES + l) * 10 + 7) : nullptr;
        double pR = partner_R ? partner_R[t] : 0.0;

        int dt_dp = (next_dp[t] >= 0) ? (next_dp[t] - t) : 99;
        int dt_dq = (next_dq[t] >= 0) ? (next_dq[t] - t) : 99;
        const double* C_up_dp = (dt_dp > 0 && dt_dp <= 6 && next_dp[t] + 16 < N) ? (sig + ((next_dp[t] + 16) * LANES + l) * 10 + 7) : nullptr;
        const double* C_up_dq = (dt_dq > 0 && dt_dq <= 6 && next_dq[t] + 16 < N) ? (sig + ((next_dq[t] + 16) * LANES + l) * 10 + 7) : nullptr;
        double h_dp = C_up_dp ? (w_pr * 0.08 * std::pow(0.55, dt_dp - 1)) : 0.0;
        double h_dq = C_up_dq ? (w_fu * 0.08 * std::pow(0.55, dt_dq - 1)) : 0.0;

        int8_t nibs[3]; uint8_t refs[3]; double pv[3], qv[3];
        int nc = get_choices(x, nibs, refs, pv, qv);

        std::vector<LaneNode> next;
        next.reserve(beam.size() * nc);
        for (int bi = 0; bi < static_cast<int>(beam.size()); ++bi) {
            const LaneNode& cur = beam[bi];
            uint8_t k0 = tile_start ? 0 : cur.k_used;
            for (int c = 0; c < nc; ++c) {
                if (refs[c] && k0 >= 4) continue;
                LaneNode nd{};
                double mabs = 0.0;
                for (int j = 0; j < 3; ++j) {
                    nd.u[j] = A[j] * cur.u[j] + B[j] * (pv[c] - x);
                    nd.v[j] = A[j] * cur.v[j] + B[j] * (qv[c] - x);
                    mabs = std::max(mabs, std::max(std::fabs(nd.u[j]), std::fabs(nd.v[j])));
                }
                double R = C[0] * nd.v[0] + C[1] * nd.v[1] + C[2] * nd.v[2];
                nd.z = Z_DECAY * cur.z + (R + pR) * INV_SQRT2;
                mabs = std::max(mabs, std::fabs(nd.z));
                if (mabs > 1.51) continue;

                double step = w_sh * nd.z * nd.z;
                if (is_K[t]) {
                    double sw = 0.0;
                    for (int j = 0; j < 3; ++j) {
                        double d = nd.u[j] - nd.v[j];
                        sw += d * d;
                    }
                    step += w_sw * sw;
                }
                if (has_dp[t] && C_fut) {
                    double e = C_fut[0] * nd.u[0] + C_fut[1] * nd.u[1] + C_fut[2] * nd.u[2];
                    step += w_pr * e * e;
                }
                if (has_dq[t] && C_fut) {
                    double e = C_fut[0] * nd.v[0] + C_fut[1] * nd.v[1] + C_fut[2] * nd.v[2];
                    step += w_fu * e * e;
                }
                if (is_M[t]) {
                    double Y = R + Y_ZCOEF * nd.z;
                    step += w_mv * Y * Y;
                    if (partner_R) {
                        double Yp = pR + Y_ZCOEF * nd.z;
                        step += w_mv * Yp * Yp;
                    }
                }
                if (h_w[t] > 0.0) {
                    double g = nd.z * nd.z;
                    for (int j = 0; j < 3; ++j) g += nd.u[j] * nd.u[j] + nd.v[j] * nd.v[j];
                    step += w_ho * h_w[t] * g;
                }

                nd.cum = cur.cum + step;
                double heur = 0.0;
                double sw_now = 0.0;
                for (int j = 0; j < 3; ++j) {
                    double d = nd.u[j] - nd.v[j];
                    sw_now += d * d;
                    heur += 0.30 * (nd.u[j] * nd.u[j] + nd.v[j] * nd.v[j]);
                }
                heur += 4.5 * sw_now + 2.0 * w_sh * nd.z * nd.z;
                if (C_up_dp) {
                    double e = C_up_dp[0] * nd.u[0] + C_up_dp[1] * nd.u[1] + C_up_dp[2] * nd.u[2];
                    heur += h_dp * e * e;
                }
                if (C_up_dq) {
                    double e = C_up_dq[0] * nd.v[0] + C_up_dq[1] * nd.v[1] + C_up_dq[2] * nd.v[2];
                    heur += h_dq * e * e;
                }
                nd.score = nd.cum + heur;
                nd.parent = bi;
                nd.nib = nibs[c];
                nd.ref = refs[c];
                nd.k_used = k0 + refs[c];
                next.push_back(nd);
            }
        }
        if (next.empty()) {
            const LaneNode& cur = beam[0];
            uint8_t k0 = tile_start ? 0 : cur.k_used;
            LaneNode nd{};
            for (int j = 0; j < 3; ++j) {
                nd.u[j] = A[j] * cur.u[j] + B[j] * (pv[0] - x);
                nd.v[j] = A[j] * cur.v[j] + B[j] * (qv[0] - x);
            }
            double R = C[0] * nd.v[0] + C[1] * nd.v[1] + C[2] * nd.v[2];
            nd.z = Z_DECAY * cur.z + (R + pR) * INV_SQRT2;
            nd.cum = cur.cum + 1e6;
            nd.score = nd.cum;
            nd.parent = 0;
            nd.nib = nibs[0];
            nd.ref = 0;
            nd.k_used = k0;
            next.push_back(nd);
        }
        if (static_cast<int>(next.size()) > W) {
            std::nth_element(next.begin(), next.begin() + W, next.end(),
                             [](const LaneNode& a, const LaneNode& b) { return a.score < b.score; });
            next.resize(W);
        }
        hist[t] = next;
        beam.swap(next);
    }

    int best_idx = 0;
    for (int i = 1; i < static_cast<int>(beam.size()); ++i) {
        if (beam[i].cum < beam[best_idx].cum) best_idx = i;
    }
    int cur_idx = best_idx;
    for (int t = N - 1; t >= 0; --t) {
        const LaneNode& nd = hist[t][cur_idx];
        nib_out[t] = nd.nib;
        ref_out[t] = nd.ref;
        const double* C = sig + (t * LANES + l) * 10 + 7;
        R_out[t] = C[0] * nd.v[0] + C[1] * nd.v[1] + C[2] * nd.v[2];
        cur_idx = nd.parent;
    }
}

} // namespace

extern "C" {

void run_tuned_per_lane_beam(
    int N, const double* sig, const uint8_t* is_K, const uint8_t* is_M, const double* h_w,
    int W, double w_sw, double w_pr, double w_fu, double w_sh, double w_mv, double w_ho,
    uint8_t* out_bytes
) {
    std::vector<int8_t> nib_all(N * LANES, 0);
    std::vector<uint8_t> ref_all(N * LANES, 0);
    #pragma omp parallel for schedule(dynamic) num_threads(2)
    for (int l = 0; l < LANES; ++l) {
        std::vector<int8_t> nl(N);
        std::vector<uint8_t> rl(N);
        std::vector<double> Rl(N);
        solve_single_lane(N, l, sig, is_K, is_M, h_w, nullptr, nullptr, W,
                          w_sw, w_pr, w_fu, w_sh, w_mv, w_ho, nl, rl, Rl);
        for (int t = 0; t < N; ++t) {
            nib_all[t * LANES + l] = nl[t];
            ref_all[t * LANES + l] = rl[t];
        }
    }
    pack_archive(N, nib_all, ref_all, out_bytes);
}

void run_alternating_pair_beam(
    int N, const double* sig, const uint8_t* is_K, const uint8_t* is_M, const double* h_w,
    int W, int passes, double w_sw, double w_pr, double w_fu, double w_sh, double w_mv, double w_ho,
    uint8_t* out_bytes
) {
    std::vector<int8_t> nib_all(N * LANES, 0);
    std::vector<uint8_t> ref_all(N * LANES, 0);
    #pragma omp parallel for schedule(dynamic) num_threads(2)
    for (int p = 0; p < PAIRS; ++p) {
        int l0 = 2 * p;
        int l1 = 2 * p + 1;
        std::vector<int8_t> n0(N), n1(N);
        std::vector<uint8_t> r0(N), r1(N);
        std::vector<double> R0(N, 0.0), R1(N, 0.0);

        for (int it = 0; it < passes; ++it) {
            const double* pR0 = (it == 0) ? nullptr : R1.data();
            solve_single_lane(N, l0, sig, is_K, is_M, h_w, pR0, is_M, W,
                              w_sw, w_pr, w_fu, w_sh, w_mv, w_ho, n0, r0, R0);
            solve_single_lane(N, l1, sig, is_K, is_M, h_w, R0.data(), is_M, W,
                              w_sw, w_pr, w_fu, w_sh, w_mv, w_ho, n1, r1, R1);
        }
        for (int t = 0; t < N; ++t) {
            nib_all[t * LANES + l0] = n0[t];
            ref_all[t * LANES + l0] = r0[t];
            nib_all[t * LANES + l1] = n1[t];
            ref_all[t * LANES + l1] = r1[t];
        }
    }
    pack_archive(N, nib_all, ref_all, out_bytes);
}

}
