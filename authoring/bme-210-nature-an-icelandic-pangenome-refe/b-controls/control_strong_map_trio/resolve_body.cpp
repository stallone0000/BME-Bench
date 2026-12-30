#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <vector>

namespace panel {
namespace {
constexpr double kNegInf = -1e300;
constexpr double kTiny = 1e-300;
struct LocusState { int t0 = 0, u0 = 0, t1 = 0, u1 = 0; };
inline double frag_locus_ev(const Row& ev, int l, int H, int m, const LocusState& st) {
    int b = l * H;
    if (m == 0) return ev[b + st.t0] + ev[b + st.u0];
    if (m == 1) return ev[b + st.t1] + ev[b + st.u1];
    return ev[b + st.t0] + ev[b + st.t1];
}
} // namespace

// Strong MAP/coordinate-ascent joint multi-locus trio solver (point estimate instead of Bayesian posterior marginalization)
Calls resolve(const Family& fam) {
    const int L = fam.loci, H = fam.h, K = L * H, N = static_cast<int>(fam.member.size());
    std::vector<double> logf(K);
    for (int j = 0; j < K; ++j) logf[j] = std::log(std::max(1e-15, fam.frequency[j]));

    std::vector<LocusState> st(L);
    for (int l = 0; l < L; ++l) {
        int best = 0;
        for (int h = 1; h < H; ++h)
            if (fam.frequency[l * H + h] > fam.frequency[l * H + best]) best = h;
        st[l] = {best, best, best, best};
    }

    std::array<std::vector<int>, 3> by_m;
    for (int i = 0; i < N; ++i) by_m[fam.member[i]].push_back(i);

    std::vector<double> fsum(N, 0.0);
    for (int i = 0; i < N; ++i)
        for (int l = 0; l < L; ++l) fsum[i] += frag_locus_ev(fam.evidence[i], l, H, fam.member[i], st[l]);

    double LL0[6][6], LL1[6][6], LL2[6][6];
    for (int iter = 0; iter < 15; ++iter) {
        bool changed = false;
        for (int l = 0; l < L; ++l) {
            int base = l * H;
            for (int i = 0; i < N; ++i) {
                fsum[i] -= frag_locus_ev(fam.evidence[i], l, H, fam.member[i], st[l]);
                if (fsum[i] < 0.0) fsum[i] = 0.0;
            }
            for (int a = 0; a < H; ++a)
                for (int b = a; b < H; ++b) {
                    double s0 = 0, s1 = 0, s2 = 0;
                    for (int i : by_m[0]) s0 += std::log(std::max(kTiny, fsum[i] + fam.evidence[i][base + a] + fam.evidence[i][base + b]));
                    for (int i : by_m[1]) s1 += std::log(std::max(kTiny, fsum[i] + fam.evidence[i][base + a] + fam.evidence[i][base + b]));
                    for (int i : by_m[2]) s2 += std::log(std::max(kTiny, fsum[i] + fam.evidence[i][base + a] + fam.evidence[i][base + b]));
                    LL0[a][b] = LL0[b][a] = s0;
                    LL1[a][b] = LL1[b][a] = s1;
                    LL2[a][b] = LL2[b][a] = s2;
                }
            int best_u0[6], best_u1[6];
            double best_v0[6], best_v1[6];
            for (int a = 0; a < H; ++a) {
                best_v0[a] = best_v1[a] = kNegInf;
                best_u0[a] = best_u1[a] = 0;
                for (int b = 0; b < H; ++b) {
                    double v0 = logf[base + a] + logf[base + b] + LL0[a][b];
                    double v1 = logf[base + a] + logf[base + b] + LL1[a][b];
                    if (v0 > best_v0[a]) { best_v0[a] = v0; best_u0[a] = b; }
                    if (v1 > best_v1[a]) { best_v1[a] = v1; best_u1[a] = b; }
                }
            }
            double best_all = kNegInf;
            LocusState nxt = st[l];
            for (int a = 0; a < H; ++a)
                for (int b = 0; b < H; ++b) {
                    double v = best_v0[a] + best_v1[b] + LL2[a][b];
                    if (v > best_all) { best_all = v; nxt = {a, best_u0[a], b, best_u1[b]}; }
                }
            if (nxt.t0 != st[l].t0 || nxt.u0 != st[l].u0 || nxt.t1 != st[l].t1 || nxt.u1 != st[l].u1) {
                st[l] = nxt;
                changed = true;
            }
            for (int i = 0; i < N; ++i) fsum[i] += frag_locus_ev(fam.evidence[i], l, H, fam.member[i], st[l]);
        }
        if (!changed) break;
    }

    Calls calls;
    calls.copies.assign(4, Row(K, 0.0));
    calls.origin.assign(N, Row(K, 0.0));
    for (int l = 0; l < L; ++l) {
        int b = l * H;
        calls.copies[0][b + st[l].t0] = 1.0;
        calls.copies[1][b + st[l].u0] = 1.0;
        calls.copies[2][b + st[l].t1] = 1.0;
        calls.copies[3][b + st[l].u1] = 1.0;
    }
    for (int i = 0; i < N; ++i) {
        int m = fam.member[i];
        double s = 0.0;
        for (int l = 0; l < L; ++l) {
            int b = l * H;
            int c0 = (m == 0) ? st[l].t0 : (m == 1 ? st[l].t1 : st[l].t0);
            int c1 = (m == 0) ? st[l].u0 : (m == 1 ? st[l].u1 : st[l].t1);
            calls.origin[i][b + c0] += fam.evidence[i][b + c0];
            calls.origin[i][b + c1] += fam.evidence[i][b + c1];
            s += fam.evidence[i][b + c0] + fam.evidence[i][b + c1];
        }
        if (s > kTiny) {
            for (int j = 0; j < K; ++j) calls.origin[i][j] /= s;
        } else {
            calls.origin[i] = fam.evidence[i];
        }
    }
    return calls;
}
} // namespace panel
