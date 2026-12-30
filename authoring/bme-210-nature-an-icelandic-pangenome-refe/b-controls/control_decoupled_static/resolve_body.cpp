#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace panel {
// Decoupled/static Stage 2: prior-weighted fragment origins and independent per-parent allele counts (no trio/cross-locus inference)
Calls resolve(const Family& fam) {
    const int L = fam.loci;
    const int H = fam.h;
    const int K = L * H;
    const int N = static_cast<int>(fam.member.size());

    Calls calls;
    calls.origin.assign(N, Row(K, 0.0));
    calls.copies.assign(4, Row(K, 0.0));

    Matrix counts(3, Row(K, 0.0));
    for (int i = 0; i < N; ++i) {
        double s = 0.0;
        for (int j = 0; j < K; ++j) {
            calls.origin[i][j] = fam.evidence[i][j] * fam.frequency[j];
            s += calls.origin[i][j];
        }
        if (s > 0.0) {
            for (int j = 0; j < K; ++j) {
                calls.origin[i][j] /= s;
                counts[fam.member[i]][j] += calls.origin[i][j];
            }
        } else {
            calls.origin[i] = fam.evidence[i];
        }
    }

    for (int l = 0; l < L; ++l) {
        for (int p = 0; p < 2; ++p) {
            double s = 0.0;
            Row w(H, 0.0);
            for (int h = 0; h < H; ++h) {
                w[h] = counts[p][l * H + h] + 0.5 * counts[2][l * H + h] + 2.0 * fam.frequency[l * H + h];
                s += w[h];
            }
            for (int h = 0; h < H; ++h) {
                double v = w[h] / s;
                calls.copies[2 * p][l * H + h] = v;
                calls.copies[2 * p + 1][l * H + h] = v;
            }
        }
    }
    return calls;
}
} // namespace panel
