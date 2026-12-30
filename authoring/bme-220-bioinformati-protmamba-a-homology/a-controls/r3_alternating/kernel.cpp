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

void solve_single_lane_clean(
    int N,
    int l,
    const double* sig,
    const uint8_t* is_K,
    const uint8_t* is_M,
    const double* h_w,
    const double* partner_R, const double* residual, double* projection,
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

    // Exact propagated future query vectors c_dp_eff[t] and c_dq_eff[t]
    // If next Dp query is at t_q (dt <= 4), free-evolution contribution of u[t] to C[t_q+16].u[t_q] is (C[t_q+16] * prod A).u[t]
    std::vector<double> cdp_eff(N * 3, 0.0), cdq_eff(N * 3, 0.0);
    std::vector<double> wdp_eff(N, 0.0), wdq_eff(N, 0.0);
    {
        double cur_c[3] = {0.0, 0.0, 0.0};
        int dist = 999;
        for (int t = N - 1; t >= 0; --t) {
            if (has_dp[t] && t + 16 < N) {
                const double* cf = sig + ((t + 16) * LANES + l) * 10 + 7;
                cur_c[0] = cf[0]; cur_c[1] = cf[1]; cur_c[2] = cf[2];
                dist = 0;
            } else if (dist < 10) {
                const double* An = sig + ((t + 1) * LANES + l) * 10 + 1;
                cur_c[0] *= An[0]; cur_c[1] *= An[1]; cur_c[2] *= An[2];
                ++dist;
            }
            if (dist >= 1 && dist <= 4) {
                cdp_eff[t * 3 + 0] = cur_c[0];
                cdp_eff[t * 3 + 1] = cur_c[1];
                cdp_eff[t * 3 + 2] = cur_c[2];
                wdp_eff[t] = 0.0;
            }
        }
    }
    {
        double cur_c[3] = {0.0, 0.0, 0.0};
        int dist = 999;
        for (int t = N - 1; t >= 0; --t) {
            if (has_dq[t] && t + 16 < N) {
                const double* cf = sig + ((t + 16) * LANES + l) * 10 + 7;
                cur_c[0] = cf[0]; cur_c[1] = cf[1]; cur_c[2] = cf[2];
                dist = 0;
            } else if (dist < 10) {
                const double* An = sig + ((t + 1) * LANES + l) * 10 + 1;
                cur_c[0] *= An[0]; cur_c[1] *= An[1]; cur_c[2] *= An[2];
                ++dist;
            }
            if (dist >= 1 && dist <= 4) {
                cdq_eff[t * 3 + 0] = cur_c[0];
                cdq_eff[t * 3 + 1] = cur_c[1];
                cdq_eff[t * 3 + 2] = cur_c[2];
                wdq_eff[t] = 0.0;
            }
        }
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
        double wdpe = wdp_eff[t], wdqe = wdq_eff[t];
        const double* cdpe = &cdp_eff[t * 3];
        const double* cdqe = &cdq_eff[t * 3];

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
                if (mabs > 1.52) continue;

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
                    e += residual[t]; step += w_pr * e * e / 12.;
                }
                if (has_dq[t] && C_fut) {
                    double e = C_fut[0] * nd.v[0] + C_fut[1] * nd.v[1] + C_fut[2] * nd.v[2];
                    e += residual[t]; step += w_fu * e * e / 12.;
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
                    heur += 0.35 * (nd.u[j] * nd.u[j] + nd.v[j] * nd.v[j]);
                }
                heur += 1.2 * sw_now + 1.5 * w_sh * nd.z * nd.z;
                if (wdpe > 0.0) {
                    double e = cdpe[0] * nd.u[0] + cdpe[1] * nd.u[1] + cdpe[2] * nd.u[2];
                    heur += wdpe * e * e;
                }
                if (wdqe > 0.0) {
                    double e = cdqe[0] * nd.v[0] + cdqe[1] * nd.v[1] + cdqe[2] * nd.v[2];
                    heur += wdqe * e * e;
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
        if(has_dp[t]||has_dq[t]){
            const double* coeff=sig+((t+16)*LANES+l)*10+7;
            const double* state=has_dp[t]?nd.u:nd.v;
            projection[t]=coeff[0]*state[0]+coeff[1]*state[1]+coeff[2]*state[2];
        }
        cur_idx = nd.parent;
    }
}

} // namespace

extern "C" {

void run_alt_pair_clean(
    int N, const double* sig, const uint8_t* is_K, const uint8_t* is_M, const double* h_w,
    int W, int passes, double w_sw, double w_pr, double w_fu, double w_sh, double w_mv, double w_ho,
    uint8_t* out_bytes
) {
    std::vector<int8_t> nib_all(N * LANES, 0);
    std::vector<uint8_t> ref_all(N * LANES, 0);
    std::vector<double> total(N);
    std::vector<std::vector<double>> proj(LANES,std::vector<double>(N)), R=proj;
    for(int it=0;it<passes;it++){
        for(int l=0;l<LANES;l++){
            std::vector<int8_t> nib(N);
            std::vector<uint8_t> ref(N);
            for(int t=0;t<N;t++) total[t]-=proj[l][t];
            double price=it==0?1.:25.;
            solve_single_lane_clean(N,l,sig,is_K,is_M,h_w,
                it || l%2 ? R[l^1].data():nullptr,total.data(),proj[l].data(),W,
                w_sw,12.*price*w_pr,12.*price*w_fu,w_sh,w_mv,w_ho,nib,ref,R[l]);
            for(int t=0;t<N;t++){
                total[t]+=proj[l][t];
                nib_all[t*LANES+l]=nib[t];
                ref_all[t*LANES+l]=ref[t];
            }
        }
    }
    pack_archive(N, nib_all, ref_all, out_bytes);
}
}
