#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <vector>

namespace panel {
namespace {
constexpr double kNegInf = -1e300;
constexpr double kTiny = 1e-300;

double softmax_vec(double* v, int n) {
    double mx = v[0];
    for (int i = 1; i < n; ++i) if (v[i] > mx) mx = v[i];
    double s = 0.0;
    for (int i = 0; i < n; ++i) { v[i] = std::exp(v[i] - mx); s += v[i]; }
    double inv = 1.0 / s;
    for (int i = 0; i < n; ++i) v[i] *= inv;
    return mx + std::log(s);
}
} // namespace

// Strong-competent-baseline Stage 2:
// Runs soft-EM to estimate per-member allele weights and locus responsibilities,
// then computes EXACT single-locus diploid trio posteriors independently per locus
// (weighted by soft locus responsibility), WITHOUT joint multi-locus coupling!
Calls resolve(const Family& fam) {
    const int L = fam.loci;
    const int H = fam.h;
    const int K = L * H;
    const int N = static_cast<int>(fam.member.size());

    std::vector<double> logf(K);
    for (int j = 0; j < K; ++j) logf[j] = std::log(std::max(1e-15, fam.frequency[j]));

    // Step 1: Soft-EM for member-specific allele mixture weights across all K paths
    std::array<Row, 3> pi;
    for (int m = 0; m < 3; ++m) {
        pi[m].resize(K);
        for (int j = 0; j < K; ++j) pi[m][j] = fam.frequency[j] / static_cast<double>(L);
    }
    Matrix resp(N, Row(K, 0.0));
    for (int it = 0; it < 20; ++it) {
        std::array<Row, 3> acc;
        for (int m = 0; m < 3; ++m) acc[m].assign(K, 0.0);
        for (int i = 0; i < N; ++i) {
            int m = fam.member[i];
            double s = 0.0;
            for (int j = 0; j < K; ++j) {
                resp[i][j] = pi[m][j] * fam.evidence[i][j];
                s += resp[i][j];
            }
            if (s > kTiny) {
                double inv = 1.0 / s;
                for (int j = 0; j < K; ++j) {
                    resp[i][j] *= inv;
                    acc[m][j] += resp[i][j];
                }
            }
        }
        // Normalize per locus with Dirichlet prior pseudocount
        for (int m = 0; m < 3; ++m) {
            for (int l = 0; l < L; ++l) {
                double sl = 0.0;
                for (int h = 0; h < H; ++h) sl += acc[m][l * H + h] + 1.0 * fam.frequency[l * H + h];
                for (int h = 0; h < H; ++h)
                    pi[m][l * H + h] = (acc[m][l * H + h] + 1.0 * fam.frequency[l * H + h]) / (sl * L);
            }
        }
    }

    // Step 2: Independent exact single-locus diploid trio posterior per locus l
    // using soft locus responsibility w_il = sum_h resp[i][l*H+h] as fractional exponent
    Calls calls;
    calls.copies.assign(4, Row(K, 0.0));
    calls.origin.assign(N, Row(K, 0.0));

    std::array<std::vector<int>, 3> by_m;
    for (int i = 0; i < N; ++i) by_m[fam.member[i]].push_back(i);

    double LL0[6][6], LL1[6][6], LL2[6][6];
    double A[6][6], B[6][6], Z0[6], Z1[6], P01[36];

    // Store per-locus posterior member copy weights for origin update
    std::array<Row, 3> post_w;
    for (int m = 0; m < 3; ++m) post_w[m].assign(K, 0.0);

    for (int l = 0; l < L; ++l) {
        int base = l * H;
        std::vector<double> wl(N, 0.0);
        for (int i = 0; i < N; ++i) {
            double s = 0.0;
            for (int h = 0; h < H; ++h) s += resp[i][base + h];
            wl[i] = s;
        }
        for (int a = 0; a < H; ++a) {
            for (int b = a; b < H; ++b) {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0;
                for (int i : by_m[0]) if (wl[i] > 1e-9)
                    s0 += wl[i] * std::log(std::max(kTiny, 0.5 * (fam.evidence[i][base + a] + fam.evidence[i][base + b])));
                for (int i : by_m[1]) if (wl[i] > 1e-9)
                    s1 += wl[i] * std::log(std::max(kTiny, 0.5 * (fam.evidence[i][base + a] + fam.evidence[i][base + b])));
                for (int i : by_m[2]) if (wl[i] > 1e-9)
                    s2 += wl[i] * std::log(std::max(kTiny, 0.5 * (fam.evidence[i][base + a] + fam.evidence[i][base + b])));
                LL0[a][b] = LL0[b][a] = s0;
                LL1[a][b] = LL1[b][a] = s1;
                LL2[a][b] = LL2[b][a] = s2;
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
        for (int a = 0; a < H; ++a)
            for (int b = 0; b < H; ++b)
                P01[a * H + b] = Z0[a] + Z1[b] + LL2[a][b];
        softmax_vec(P01, H * H);

        double pt0[6] = {}, pt1[6] = {};
        for (int a = 0; a < H; ++a)
            for (int b = 0; b < H; ++b) {
                pt0[a] += P01[a * H + b];
                pt1[b] += P01[a * H + b];
            }
        for (int a = 0; a < H; ++a) {
            calls.copies[0][base + a] = pt0[a];
            calls.copies[2][base + a] = pt1[a];
            for (int b = 0; b < H; ++b) {
                calls.copies[1][base + b] += pt0[a] * std::exp(A[a][b] - Z0[a]);
                calls.copies[3][base + b] += pt1[a] * std::exp(B[a][b] - Z1[a]);
            }
        }
        for (int h = 0; h < H; ++h) {
            post_w[0][base + h] = 0.5 * (calls.copies[0][base + h] + calls.copies[1][base + h]);
            post_w[1][base + h] = 0.5 * (calls.copies[2][base + h] + calls.copies[3][base + h]);
            post_w[2][base + h] = 0.5 * (calls.copies[0][base + h] + calls.copies[2][base + h]);
        }
    }

    for (int i = 0; i < N; ++i) {
        int m = fam.member[i];
        double s = 0.0;
        for (int j = 0; j < K; ++j) {
            calls.origin[i][j] = post_w[m][j] * fam.evidence[i][j];
            s += calls.origin[i][j];
        }
        if (s > kTiny) for (int j = 0; j < K; ++j) calls.origin[i][j] /= s;
        else calls.origin[i] = fam.evidence[i];
    }
    return calls;
}
} // namespace panel
